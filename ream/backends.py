# Copyright (c) 2026. Samsung Electronics Co., Ltd.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""

Model backends for architectures whose MoE block does not match the default
Qwen/GLM layout that ``Merger`` assumes (``model.model.layers[i].mlp`` with a
single ``.gate`` Linear and ``.experts``).

A backend encapsulates *only* the architecture-specific operations:
  - where the decoder layers live,
  - how to collect per-expert gate logits / outputs / activations over calibration,
  - how to prune the router after experts are merged.

Everything else -- saliency (``reap``/``freq``), grouping (``pseudo_group``) and the
permutation-aligned weighted merge (``Merger._merge``) -- is reused unchanged, so a
backend stays a thin adapter rather than a reimplementation of REAM.

Currently provides ``GemmaBackend`` for ``google/gemma-4-*`` (Gemma4 text MoE), where
each decoder layer runs a DENSE ``mlp`` AND a routed-expert block in PARALLEL:
    h = post_ffn_norm(residual + post_ffn_norm_1(mlp(x)) + post_ffn_norm_2(experts(x)))
The routed experts live at ``layer.experts`` (Gemma4TextExperts, packed gate_up/down)
and the router at ``layer.router`` (norm + proj + scale + per_expert_scale). Only the
routed experts are merged; the parallel dense MLP is left untouched.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .ream import pseudo_group
from .saliency import reap, freq
from .weight_utils import experts_weight_matrix, pca_reduce
from .utils import normalize_rows


def is_gemma_model(model) -> bool:
    """True for Gemma-4 MoE models (multimodal Gemma4ForConditionalGeneration with text MoE)."""
    name = model.__class__.__name__.lower()
    if "gemma" in name:
        return True
    arch = getattr(model.config, "architectures", None) or []
    return any("gemma" in a.lower() for a in arch)


class GemmaBackend:
    """REAM backend for Gemma-4 text MoE. Driven by ``Merger`` when the model is Gemma."""

    def __init__(self, merger):
        self.merger = merger
        self.model = merger.model
        self.device = merger.device
        self.lm = self.model.model.language_model            # text decoder stack
        self.layers = self.lm.layers
        tcfg = self.model.config.get_text_config()
        self.top_k = tcfg.top_k_experts
        self.n_experts = self.layers[0].experts.num_experts

    # ---- layout ----------------------------------------------------------------
    def get_layers(self):
        return self.layers

    def num_experts(self, layer):
        return layer.experts.num_experts

    # ---- calibration -----------------------------------------------------------
    # REAM paper Table 1 calibration recipe (https://...ream blog). Per-domain
    # (n_sequences, max_tokens); proportions by total tokens are ~8% / 68% / 24%.
    PAPER_CALIB = [
        ("c4",   512, 128),
        ("math", 1024, 512),
        ("code", 512, 512),
    ]

    def build_calib(self, tokenizer, calib_size, calib_seq, seed):
        """Build calibration with the model's own tokenizer (REAM's bundled qwen3 .pt batches
        are wrong-tokenizer for Gemma). Reproduces the REAM paper's Table 1 recipe by calling
        REAM's own create_batch per domain (c4 512x128, math 1024x512, code 512x512) and
        concatenating -- i.e. the 8/68/24 token mix the paper uses, NOT the repo-default
        0/30/70 code-heavy mix. create_batch handles the same filtering/padding as the
        bundled batches, just driven by the live tokenizer."""
        from data.calibration_data import create_batch
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        ids, masks = [], []
        for dset, n_seq, seq_len in self.PAPER_CALIB:
            print(f"[GemmaBackend] building calib '{dset}' {n_seq}x{seq_len} (live tokenizer)", flush=True)
            b = create_batch(tokenizer, dset, n_seq, seq_len, seed=seed)
            # pad each domain to the longest seq_len so they can be stacked into one batch
            ids.append(b["input_ids"])
            masks.append(b["attention_mask"])
        max_len = max(t.shape[1] for t in ids)
        def _pad(t, val):
            return t if t.shape[1] == max_len else F.pad(t, (0, max_len - t.shape[1]), value=val)
        input_ids = torch.cat([_pad(t, tokenizer.pad_token_id) for t in ids], dim=0)
        attention_mask = torch.cat([_pad(m, 0) for m in masks], dim=0)
        print(f"[GemmaBackend] paper-recipe calib batch {tuple(input_ids.shape)} "
              f"({sum(t.shape[0] for t in ids)} seqs, mix c4/math/code by token "
              f"~8/68/24)", flush=True)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    # ---- collection ------------------------------------------------------------
    @torch.no_grad()
    def collect(self, layer, batch, bs, saliency_kind, act_samples, gated_sim, use_gate_output):
        """Run the WHOLE model forward over calibration; hook this layer's router+experts.

        Returns the same ``expert_outs`` dict the Qwen path produces:
            {'gate': [ (B,S,E) ... ], 'hid_act': [ (E,<=BS,I) ... ], 'final': (E,1,H), 'saliency': (E,)}
        Because previously-merged layers are already modified in place, the hidden states
        feeding this layer are the refreshed (post-merge) ones -- i.e. sequential=True is
        satisfied implicitly by re-running the real forward each step (no hand-rolled
        decoder forward, so the parallel dense MLP + sliding-window attention stay correct).
        """
        E = layer.experts.num_experts
        acc = {"gate": [], "hid_act": [], "final": 0.0, "saliency": 0.0}
        n_batches = max(1, batch["input_ids"].shape[0] // bs)
        captured = {}

        def router_hook(mod, inp, out):
            x = inp[0]                                         # (B*S, H) flat hidden states
            xa = mod.norm(x) * mod.scale * mod.scalar_root_size
            captured["gate_logits"] = mod.proj(xa).detach()   # (B*S, E) pre-softmax scores

        def experts_hook(mod, inp, out):
            x = inp[0]
            BS = x.shape[0]
            gate_logits = captured["gate_logits"]
            if gated_sim:
                soft = F.softmax(gate_logits, dim=-1, dtype=torch.float)
            sub = None
            if act_samples > 0 and BS > act_samples:
                sub = np.random.permutation(BS)[:act_samples]  # one shared subsample, token-aligned
            gu, dn = mod.gate_up_proj, mod.down_proj
            outs = acts = None
            for i in range(E):
                gate, up = F.linear(x, gu[i]).chunk(2, dim=-1)
                a = mod.act_fn(gate) * up                      # (B*S, I)
                o = F.linear(a, dn[i])                          # (B*S, H)
                if gated_sim:
                    o = o * soft[:, i].view(-1, 1)              # gated output (REAM run_all_experts)
                a_s = a[sub] if sub is not None else a
                if outs is None:
                    outs = torch.zeros(E, BS, o.shape[1], dtype=o.dtype, device=o.device)
                    acts = torch.zeros(E, a_s.shape[0], a_s.shape[1], dtype=a.dtype, device=a.device)
                outs[i] = o
                acts[i] = a_s
            captured["out_full"] = outs                        # (E,B*S,H) -- reap consumes per-token OUTPUT
            captured["final"] = outs.mean(1, keepdim=True)     # (E,1,H) -- grouping logits
            captured["acts"] = acts                            # (E,<=BS,I) -- merge alignment only

        hr = layer.router.register_forward_hook(router_hook)
        he = layer.experts.register_forward_hook(experts_hook)
        try:
            for i0 in tqdm(range(0, batch["input_ids"].shape[0], bs), desc="collect", leave=False):
                ids = batch["input_ids"][i0:i0 + bs].to(self.device)
                am = batch["attention_mask"][i0:i0 + bs].to(self.device)
                self.model(input_ids=ids, attention_mask=am, use_cache=False)
                g = captured["gate_logits"]
                B, S = ids.shape[0], ids.shape[1]
                g3 = g.view(B, S, E)
                if use_gate_output:
                    acc["gate"].append(g3.detach().cpu())
                acc["hid_act"].append(captured["acts"].detach().cpu())
                if saliency_kind == "reap":
                    acc["saliency"] = acc["saliency"] + (reap(g3, captured["out_full"], top_k=self.top_k) / n_batches)
                else:
                    acc["saliency"] = acc["saliency"] + (freq(g3, top_k=self.top_k) / n_batches)
                acc["final"] = acc["final"] + (captured["final"].detach().cpu() / n_batches)
        finally:
            hr.remove()
            he.remove()
        return acc

    # ---- router pruning --------------------------------------------------------
    @torch.no_grad()
    def prune_router(self, layer, experts_to_keep):
        """Shrink router.proj rows and per_expert_scale to the kept experts."""
        keep_t = torch.as_tensor(experts_to_keep)
        router = layer.router
        orig_w = router.proj.weight.data
        new_proj = nn.Linear(router.proj.in_features, len(experts_to_keep), bias=False,
                             device=self.device, dtype=orig_w.dtype)
        new_proj.weight.copy_(orig_w[keep_t.to(orig_w.device)])
        router.proj = new_proj
        router.per_expert_scale = nn.Parameter(
            router.per_expert_scale.data[keep_t.to(self.device)], requires_grad=False)
        if hasattr(router, "num_experts"):
            router.num_experts = len(experts_to_keep)
