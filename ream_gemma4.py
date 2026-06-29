#!/usr/bin/env python3
"""
REAM expert-merging for google/gemma-4-26B-A4B-it (Gemma-4 MoE).

Gemma-4 differs from REAM's Qwen/GLM design:
  - Each decoder layer runs a DENSE mlp AND a 128-expert MoE in PARALLEL, summed.
  - MoE lives at  layer.experts (Gemma4TextExperts: packed gate_up_proj[E,2*I,H], down_proj[E,H,I])
    and          layer.router  (Gemma4TextRouter: norm, proj[E,H], scale[H], per_expert_scale[E]).
  - Router math: x = norm(x)*scale*scalar_root_size; probs = softmax(proj(x));
    top_k_weights,idx = topk(probs); weights /= sum; weights *= per_expert_scale[idx].

This script reuses REAM's core algorithm (saliency = reap/freq, pseudo_group grouping, permutation-
aligned saliency-weighted merge) from /tmp/ream, but:
  - accesses Gemma module paths (layer.experts / layer.router),
  - collects per-expert outputs/activations + router logits via FORWARD HOOKS on the real model
    (no hand-rolled forward — avoids replicating the parallel dense+MoE + sliding-window attention),
  - runs the model's own forward over calibration data once per "sequential" step.

Merges ONLY the routed experts; the parallel dense MLP is left untouched.

Usage:
  HF_TOKEN=... CUDA_VISIBLE_DEVICES=4 \
  python3 ream_gemma4.py --model /data/anazir/models/gemma-4-26B-A4B-it \
     --merge_size 96 --group_size 16 --save_path /data/anazir/models/gemma-4-26B-A4B-it-REAM-96
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, "/tmp/ream")
from ream.ream import pseudo_group              # grouping (saliency + logits + gate sim)
from ream.saliency import reap, freq            # expert saliency
from ream.weight_utils import experts_weight_matrix, pca_reduce, apply_perm_to_ffn
from ream.utils import normalize_rows
from scipy.optimize import linear_sum_assignment


def get_text_model(model):
    return model.model.language_model


@torch.no_grad()
def collect_layer_io(model, layer, batch, device, bs, saliency_kind, act_samples, gated_sim):
    """Forward the WHOLE model over calibration data; hook this layer's router+experts to collect:
       gate logits (B*S,E), per-expert mean output (E,1,H), sampled per-expert activations (E,<BS,I).
    Returns dict like REAM's expert_outs. Uses the model's real forward (parallel dense+MoE included)."""
    E = layer.experts.num_experts
    H = layer.router.proj.weight.shape[1]
    acc = {"gate": [], "hid_act": [], "final": 0.0, "saliency": 0.0}
    n_batches = max(1, batch["input_ids"].shape[0] // bs)

    captured = {}

    def router_hook(mod, inp, out):
        # Gemma4TextRouter returns (router_probabilities, top_k_weights, top_k_index)
        x = inp[0]                                   # (B*S, H) already-flat hidden states
        xa = mod.norm(x) * mod.scale * mod.scalar_root_size
        logits = mod.proj(xa)                        # (B*S, E) pre-softmax expert scores
        captured["gate_logits"] = logits.detach()

    def experts_hook(mod, inp, out):
        # inp = (hidden_states_flat (B*S,H), top_k_index, top_k_weights)
        # Mirror REAM run_all_experts: gate the OUTPUT, keep FULL per-token outputs for reap saliency,
        # subsample only the *activations* (used for merge alignment), and use a SINGLE shared
        # permutation so subsampled rows stay token-aligned across experts (REAM uses one np.permutation
        # per call too, but reap consumes the full `final`, not the subsampled `act`).
        x = inp[0]
        BS = x.shape[0]
        gate_logits = captured["gate_logits"]        # (B*S, E)
        if gated_sim:
            soft = F.softmax(gate_logits, dim=-1, dtype=torch.float)  # (B*S,E)
        outs = None; acts = None                     # outs: full gated per-token output (E,B*S,H); acts: (E,<=BS,I)
        sub = None
        if act_samples > 0 and BS > act_samples:
            sub = np.random.permutation(BS)[:act_samples]   # ONE shared subsample for all experts
        gu = mod.gate_up_proj; dn = mod.down_proj
        for i in range(E):
            gate, up = F.linear(x, gu[i]).chunk(2, dim=-1)
            a = mod.act_fn(gate) * up                # (B*S, I)
            o = F.linear(a, dn[i])                   # (B*S, H)
            if gated_sim:
                o = o * soft[:, i].view(-1, 1)       # gated output, as in REAM run_all_experts
            a_s = a[sub] if sub is not None else a
            if outs is None:
                outs = torch.zeros(E, BS, o.shape[1], dtype=o.dtype, device=o.device)   # FULL per-token output
                acts = torch.zeros(E, a_s.shape[0], a_s.shape[1], dtype=a.dtype, device=a.device)
            outs[i] = o
            acts[i] = a_s
        captured["out_full"] = outs                  # (E, B*S, H) -- reap consumes this (REAP Eq.9 on OUTPUT)
        captured["final"] = outs.mean(1, keepdim=True)  # (E,1,H) -- grouping logits, as REAM final.mean(1)
        captured["acts"] = acts                      # (E,<=BS,I) -- for merge permutation alignment only
        captured["gate3"] = gate_logits.view(1, BS, E)

    hr = layer.router.register_forward_hook(router_hook)
    he = layer.experts.register_forward_hook(experts_hook)
    try:
        for i0 in tqdm(range(0, batch["input_ids"].shape[0], bs), desc="collect", leave=False):
            ids = batch["input_ids"][i0:i0 + bs].to(device)
            am = batch["attention_mask"][i0:i0 + bs].to(device)
            model(input_ids=ids, attention_mask=am, use_cache=False)
            g = captured["gate_logits"]              # (B*S,E)
            B = ids.shape[0]; S = ids.shape[1]
            g3 = g.view(B, S, E)
            acc["gate"].append(g3.detach().cpu())
            acc["hid_act"].append(captured["acts"].detach().cpu())
            # REAP saliency (paper Eq. 9) operates on the per-token expert OUTPUT (E,B*S,H), as REAM does.
            if saliency_kind == "reap":
                acc["saliency"] = acc["saliency"] + (reap(g3, captured["out_full"], top_k=TOPK) / n_batches)
            else:
                acc["saliency"] = acc["saliency"] + (freq(g3, top_k=TOPK) / n_batches)
            acc["final"] = acc["final"] + (captured["final"].detach().cpu() / n_batches)
    finally:
        hr.remove(); he.remove()
    return acc


@torch.no_grad()
def merge_one_group(experts, group, saliency, expert_weights, expert_act, merging, device):
    """Permutation-aligned saliency-weighted merge of packed experts (mirrors REAM _merge, weights+logits)."""
    g0 = group[0]
    merged_gu = experts.gate_up_proj.data[g0].clone()
    merged_dn = experts.down_proj.data[g0].clone()
    if len(group) == 1 or merging == "none":
        return merged_gu, merged_dn

    sal = saliency.cpu().numpy() if isinstance(saliency, torch.Tensor) else saliency
    w = sal[group]; w = w / w.sum()

    use_logits = "logits" in merging
    use_weights = "weights" in merging
    I = experts.gate_up_proj.shape[1] // 2  # intermediate dim (gate half)

    if use_logits:
        act = expert_act.permute(0, 2, 1).float()          # (E, I, BS)
        cen = normalize_rows(act[g0].to(device)) if act.shape[-1] > 1 else act[g0].to(device)
    if use_weights:
        ew = normalize_rows(expert_weights)

    perms = []
    for idx in group[1:]:
        cost = 0
        if use_logits:
            aj = act[idx].to(device)
            aj = normalize_rows(aj) if aj.shape[-1] > 1 else aj
            cost = cost + torch.cdist(cen, aj).cpu().numpy()
        if use_weights:
            cost = cost + torch.cdist(ew[g0].to(device), ew[idx].to(device)).cpu().numpy()
        _, col = linear_sum_assignment(cost)
        perms.append(col)

    # weighted average with neuron permutation alignment on the intermediate dim I
    gu = (merged_gu.float() * w[0])
    dn = (merged_dn.float() * w[0])
    for j, idx in enumerate(group[1:]):
        perm = perms[j]
        gu_j = experts.gate_up_proj.data[idx].float()       # (2I, H)
        dn_j = experts.down_proj.data[idx].float()          # (H, I)
        # align the I neurons: gate_up rows are [gate(0:I) ; up(I:2I)], down cols are I
        gu_j = torch.cat([gu_j[:I][perm], gu_j[I:][perm]], dim=0)
        dn_j = dn_j[:, perm]
        gu = gu + w[j + 1] * gu_j.to(gu.device)
        dn = dn + w[j + 1] * dn_j.to(dn.device)
    return gu.to(merged_gu.dtype), dn.to(merged_dn.dtype)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--merge_size", type=int, required=True)
    ap.add_argument("--group_size", type=int, default=16)
    ap.add_argument("--saliency", default="reap", choices=["reap", "freq"])
    ap.add_argument("--merging", default="logits+weights")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--calib_size", type=int, default=512)
    ap.add_argument("--calib_seq", type=int, default=512)
    ap.add_argument("--pca_dim", type=int, default=64)
    ap.add_argument("--act_samples", type=int, default=4096)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda:0"
    torch.manual_seed(0)
    print(f"loading {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True).eval().to(dev)
    tcfg = model.config.get_text_config()
    global TOPK
    TOPK = tcfg.top_k_experts
    lm = get_text_model(model)
    n_layers = len(lm.layers)
    E0 = lm.layers[0].experts.num_experts
    print(f"layers={n_layers} experts/layer={E0} top_k={TOPK} -> merge to {args.merge_size}", flush=True)

    # calibration: reuse REAM's qwen3 math+code batches? No -- different tokenizer. Build from wikitext-style
    # neutral text via the model tokenizer (REAM's mix is c4+math+code; we use a math+code-ish slice).
    import datasets
    texts = []
    ds = datasets.load_dataset("AI-MO/NuminaMath-1.5", split="train", streaming=True)
    for ex in ds:
        s = ex.get("solution") or ""
        if len(s) > 400:
            texts.append(s)
        if len(texts) >= args.calib_size:
            break
    enc = tok(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=args.calib_seq)
    batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    print(f"calib batch {batch['input_ids'].shape}", flush=True)

    t0 = time.time()
    for li in range(n_layers):
        layer = lm.layers[li]
        E = layer.experts.num_experts
        if args.merge_size >= E:
            continue
        acc = collect_layer_io(model, layer, batch, dev, args.batch_size,
                               args.saliency, args.act_samples, gated_sim=True)
        gate_logits = torch.cat(acc["gate"]).view(-1, E)            # (B*S, E)
        expert_logits = acc["final"]                                # (E,1,H)
        expert_act = torch.cat(acc["hid_act"], dim=1)               # (E, <BS, I)
        saliency = acc["saliency"]
        zeros = saliency == 0
        if zeros.any():
            saliency[zeros] = min(0.5, saliency[saliency > 0].min().item())

        # weight features for grouping (PCA of packed expert weights)
        ew = experts_weight_matrix(layer.experts)                   # (E, H, 3I)-ish
        wsz = ew.shape
        ew_low = pca_reduce(normalize_rows(ew).flatten(0, 1), r=args.pca_dim).reshape(E, -1, args.pca_dim)

        cl, cen = pseudo_group(saliency, expert_logits=expert_logits, k=args.merge_size,
                               gate_logits=gate_logits, group_size=args.group_size)
        groups = []
        for jg in range(args.merge_size):
            grp = list(map(int, np.where(cl == jg)[0]))
            if cen is not None and len(grp) > 1:
                grp = sorted(grp, key=lambda g: g not in cen)
            groups.append(np.asarray(grp))

        keep = sorted(int(g[0]) for g in groups)
        new_gu = torch.empty(args.merge_size, *layer.experts.gate_up_proj.shape[1:],
                             dtype=layer.experts.gate_up_proj.dtype)
        new_dn = torch.empty(args.merge_size, *layer.experts.down_proj.shape[1:],
                             dtype=layer.experts.down_proj.dtype)
        keep_pos = {k: i for i, k in enumerate(keep)}
        for grp in groups:
            gu, dn = merge_one_group(layer.experts, list(map(int, grp)), saliency, ew_low,
                                     expert_act, args.merging, dev)
            new_gu[keep_pos[int(grp[0])]] = gu
            new_dn[keep_pos[int(grp[0])]] = dn

        keep_t = torch.tensor(keep)
        # snapshot original router weight BEFORE replacing the module
        orig_router_w = layer.router.proj.weight.data.clone()
        layer.experts.gate_up_proj = nn.Parameter(new_gu.to(dev), requires_grad=False)
        layer.experts.down_proj = nn.Parameter(new_dn.to(dev), requires_grad=False)
        layer.experts.num_experts = args.merge_size
        # prune router: proj rows + per_expert_scale on kept experts
        new_proj = nn.Linear(layer.router.proj.in_features, args.merge_size, bias=False,
                             device=dev, dtype=layer.router.proj.weight.dtype)
        with torch.no_grad():
            new_proj.weight.copy_(orig_router_w[keep_t.to(orig_router_w.device)])
        layer.router.proj = new_proj
        layer.router.per_expert_scale = nn.Parameter(layer.router.per_expert_scale.data[keep_t.to(dev)],
                                                     requires_grad=False)
        if hasattr(layer.router, "num_experts"):
            layer.router.num_experts = args.merge_size
        print(f"layer {li}: {E}->{args.merge_size} | grp sizes "
              f"{np.bincount([len(g) for g in groups]).tolist()}", flush=True)

    tcfg.num_experts = args.merge_size
    if hasattr(model.config, "num_experts"):
        model.config.num_experts = args.merge_size
    print(f"merge done in {time.time()-t0:.0f}s; params now {model.num_parameters()/1e9:.2f}B", flush=True)

    os.makedirs(args.save_path, exist_ok=True)
    tok.save_pretrained(args.save_path)
    model.save_pretrained(args.save_path, safe_serialization=True, max_shard_size="4GB")
    print("saved to", args.save_path, flush=True)


if __name__ == "__main__":
    main()
