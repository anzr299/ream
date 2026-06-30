"""Build the REAM-paper Table-1 calibration batch (c4 512x128, math 1024x512, code 512x512
= ~8/68/24 by tokens) for a given tokenizer, saved as ONE pre-concatenated .pt the merger
can load via --calib_batch_file. Reuses REAM's own create_batch per domain."""
import sys, argparse, torch
import torch.nn.functional as F
sys.path.insert(0, '/tmp/ream')
from transformers import AutoTokenizer
from data.calibration_data import create_batch

PAPER = [("c4", 512, 128), ("math", 1024, 512), ("code", 512, 512)]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id

ids, masks = [], []
for dset, n_seq, seq_len in PAPER:
    print(f"building '{dset}' {n_seq}x{seq_len}", flush=True)
    b = create_batch(tok, dset, n_seq, seq_len, seed=args.seed)
    ids.append(b["input_ids"]); masks.append(b["attention_mask"])
max_len = max(t.shape[1] for t in ids)
def _pad(t, v): return t if t.shape[1] == max_len else F.pad(t, (0, max_len - t.shape[1]), value=v)
input_ids = torch.cat([_pad(t, tok.pad_token_id) for t in ids], dim=0)
attention_mask = torch.cat([_pad(m, 0) for m in masks], dim=0)
batch = {"input_ids": input_ids, "attention_mask": attention_mask}
torch.save(batch, args.out)
nonpad = attention_mask.sum().item()
print(f"saved {args.out}: {tuple(input_ids.shape)} ({sum(t.shape[0] for t in ids)} seqs, "
      f"{nonpad:,} non-pad tokens, mix c4/math/code ~8/68/24)", flush=True)
