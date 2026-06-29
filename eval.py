#!/usr/bin/env python3
"""
Evaluate REAM-merged (or baseline) MoE models on lm-eval tasks (GSM8K, MMLU, ...).

Supports both Qwen3.6-35B-A3B (model.model.layers) and Gemma-4-26B-A4B
(model.model.language_model.layers). Forces single-GPU load to avoid the
Qwen3.6 hybrid-SSM multi-GPU sharding bug (NaN logits under device_map).

Usage:
  # GSM8K on REAM-merged Qwen3.6
  CUDA_VISIBLE_DEVICES=0 HF_TOKEN=... python3 eval.py \\
      --model /data/anazir/models/Qwen3.6-35B-A3B-REAM-192 \\
      --label ream-192 --tasks gsm8k \\
      --apply-chat-template --max-gen-toks 1024 \\
      --out-json results/ream-moe35b.json

  # MMLU + GSM8K on Gemma-4 baseline
  CUDA_VISIBLE_DEVICES=1 HF_TOKEN=... python3 eval.py \\
      --model /data/models/gemma-4-26B-A4B-it \\
      --label gemma4-baseline --tasks gsm8k,mmlu \\
      --apply-chat-template --fewshot-as-multiturn --batch-size 1 \\
      --out-json results/gemma4-tasks.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _get_layers(model):
    """Locate decoder layers regardless of arch (Qwen vs Gemma-4 multimodal)."""
    m = model.model
    if hasattr(m, "layers"):
        return m.layers
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model.layers
    raise AttributeError("could not locate decoder layers")


def count_experts(model):
    """Return (experts_per_layer list, total_routed_params).
    Experts live at layer.mlp.experts (Qwen) or layer.experts (Gemma-4)."""
    per_layer, routed_params = [], 0
    for layer in _get_layers(model):
        exp = getattr(layer, "experts", None)
        if exp is None:
            mlp = getattr(layer, "mlp", None)
            exp = getattr(mlp, "experts", None) if mlp is not None else None
        if exp is None:
            continue
        n = exp.num_experts if hasattr(exp, "num_experts") else len(exp)
        per_layer.append(n)
        for p in exp.parameters():
            routed_params += p.numel()
    return per_layer, routed_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tasks", default="gsm8k",
                    help="comma-separated lm-eval task names, e.g. gsm8k,mmlu")
    ap.add_argument("--num-fewshot", type=int, default=None,
                    help="override few-shot count (default: each task's own default)")
    ap.add_argument("--batch-size", default="16")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-gen-toks", type=int, default=1024,
                    help="generation budget; reasoning models need >256 to reach the answer marker")
    ap.add_argument("--apply-chat-template", action="store_true",
                    help="wrap prompts in the model chat template (required for instruct/reasoning models)")
    ap.add_argument("--fewshot-as-multiturn", action="store_true",
                    help="emit few-shot examples as separate chat turns (recommended for MMLU)")
    ap.add_argument("--out-json", default="eval_results.json")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"loading {args.model} on single GPU", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).eval().to("cuda:0")

    per_layer, routed_params = count_experts(model)
    total_params = sum(p.numel() for p in model.parameters())
    if per_layer:
        print(f"experts/layer: min={min(per_layer)} max={max(per_layer)} "
              f"(n_moe_layers={len(per_layer)})", flush=True)
    print(f"total params={total_params/1e9:.2f}B  "
          f"routed-expert params={routed_params/1e9:.2f}B", flush=True)

    import lm_eval
    from lm_eval.models.huggingface import HFLM

    bs = args.batch_size if args.batch_size == "auto" else int(args.batch_size)
    hflm_kwargs = dict(pretrained=model, tokenizer=tok, batch_size=bs,
                       max_gen_toks=args.max_gen_toks)
    if args.apply_chat_template:
        hflm_kwargs["enable_thinking"] = False
    lm = HFLM(**hflm_kwargs)

    t0 = time.time()
    res = lm_eval.simple_evaluate(
        model=lm, tasks=tasks,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        apply_chat_template=args.apply_chat_template,
        fewshot_as_multiturn=args.fewshot_as_multiturn,
    )
    eval_secs = time.time() - t0

    task_results = {}
    for tname, r in res["results"].items():
        task_results[tname] = {
            k: (v * 100 if isinstance(v, float) and "acc" in k and "stderr" not in k else v)
            for k, v in r.items() if "," in k
        }
        # also surface GSM8K exact-match keys at top level for convenience
        if tname == "gsm8k":
            task_results[tname]["gsm8k_strict"] = r.get("exact_match,strict-match", None)
            task_results[tname]["gsm8k_flexible"] = r.get("exact_match,flexible-extract", None)
            if task_results[tname]["gsm8k_strict"] is not None:
                task_results[tname]["gsm8k_strict"] *= 100
            if task_results[tname]["gsm8k_flexible"] is not None:
                task_results[tname]["gsm8k_flexible"] *= 100

    row = {
        "label": args.label,
        "model": args.model,
        "tasks": tasks,
        "num_fewshot": args.num_fewshot,
        "apply_chat_template": args.apply_chat_template,
        "fewshot_as_multiturn": args.fewshot_as_multiturn,
        "max_gen_toks": args.max_gen_toks,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "total_params_B": round(total_params / 1e9, 3),
        "routed_expert_params_B": round(routed_params / 1e9, 3),
        "experts_per_layer": per_layer if per_layer else None,
        "eval_secs": round(eval_secs),
        "results": task_results,
    }
    print(json.dumps(row, indent=2), flush=True)

    out = Path(args.out_json)
    rows = json.loads(out.read_text()) if out.exists() else []
    rows.append(row)
    out.write_text(json.dumps(rows, indent=2))
    print(f"appended to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
