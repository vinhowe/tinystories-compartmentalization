"""Evaluate translation quality: given first half, how well does model predict second half?

Feeds [TRANS] [story in comp A] [TRANS] and measures:
1. Loss on second half (comp B tokens) with teacher forcing
2. Top-1 accuracy on second half tokens
"""

import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F
import tiktoken

from model import LLaMANano, ModelConfig
from data.data import DATA_DIR
from data.data_variant_tokenizer import (VariantTokenizerDataset, prepare_variant_tokenized,
                                     expand_sequence)
import os

ORIG_VOCAB = 50257


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=str)
    p.add_argument("--c", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--n_pairs", type=int, default=100)
    p.add_argument("--variant_tokenizer", action="store_true")
    p.add_argument("--target_expansion", type=float, default=1.5)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--show_examples", type=int, default=3)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = ModelConfig(**ckpt["config"])
    model = LLaMANano(config).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    enc = tiktoken.get_encoding("gpt2")
    orig_bin = os.path.join(DATA_DIR, f"train_{args.seq_len}.bin")
    orig_data = np.memmap(orig_bin, dtype=np.uint16, mode="r")
    chunk_size = args.seq_len + 1
    n_seqs = len(orig_data) // chunk_size

    variant_ds = None
    if args.variant_tokenizer:
        train_bin, _ = prepare_variant_tokenized(args.c, args.seq_len)
        variant_ds = VariantTokenizerDataset(train_bin, args.c, args.seq_len,
                                              target_expansion=args.target_expansion)

    trans_tokens = [args.c * ORIG_VOCAB + i for i in range(args.c)]
    rng = np.random.default_rng(42)

    print(f"Checkpoint: {args.checkpoint} (step {ckpt.get('step', '?')})")
    print(f"Variant tokenizer: {args.variant_tokenizer}")
    print(f"Evaluating {args.n_pairs} translation pairs...")

    all_losses = []
    all_accs = []

    with torch.no_grad():
        for pair_idx in range(args.n_pairs):
            idx = rng.integers(0, n_seqs)
            start = idx * chunk_size
            orig = orig_data[start:start + args.seq_len].astype(np.int64)

            ci, cj = rng.choice(args.c, size=2, replace=False)
            ci, cj = int(ci), int(cj)

            if variant_ds is not None:
                exp_i = expand_sequence(orig.tolist(), variant_ds.expansion_caches[ci])
                exp_j = expand_sequence(orig.tolist(), variant_ds.expansion_caches[cj])
                # Fit both halves
                content_budget = args.seq_len - 2
                # Walk forward to find how much base content fits
                n_base = 0
                li = lj = 0
                while n_base < len(orig):
                    tok = int(orig[n_base])
                    ai = len(variant_ds.expansion_caches[ci].get(tok, [tok]))
                    aj = len(variant_ds.expansion_caches[cj].get(tok, [tok]))
                    if li + ai + lj + aj > content_budget:
                        break
                    li += ai; lj += aj; n_base += 1
                exp_i = expand_sequence(orig[:n_base].tolist(), variant_ds.expansion_caches[ci])
                exp_j = expand_sequence(orig[:n_base].tolist(), variant_ds.expansion_caches[cj])
                src = [t + ci * ORIG_VOCAB for t in exp_i]
                dst = [t + cj * ORIG_VOCAB for t in exp_j]
            else:
                half_len = (args.seq_len - 2) // 2
                src = (orig[:half_len] + ci * ORIG_VOCAB).tolist()
                dst = (orig[:half_len] + cj * ORIG_VOCAB).tolist()

            # Build: [TRANS] [src] [TRANS] [dst]
            full = [trans_tokens[ci]] + src + [trans_tokens[cj]] + dst
            if len(full) > args.seq_len + 1:
                full = full[:args.seq_len + 1]

            x = torch.zeros(1, args.seq_len, dtype=torch.long, device=args.device)
            y = torch.zeros(1, args.seq_len, dtype=torch.long, device=args.device)
            L = min(len(full) - 1, args.seq_len)
            x[0, :L] = torch.tensor(full[:L])
            y[0, :L] = torch.tensor(full[1:L + 1])

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)

            # Second half starts after [TRANS][src][TRANS]
            second_start = 1 + len(src) + 1
            if second_start >= L:
                continue

            # Loss and accuracy on second half
            second_logits = logits[0, second_start - 1:L - 1]  # predictions for positions second_start..L-1
            second_targets = y[0, second_start - 1:L - 1]
            n_toks = second_logits.shape[0]
            if n_toks == 0:
                continue

            loss = F.cross_entropy(second_logits.float(), second_targets).item()
            preds = second_logits.argmax(dim=-1)
            acc = (preds == second_targets).float().mean().item()

            all_losses.append(loss)
            all_accs.append(acc)

            if pair_idx < args.show_examples:
                src_text = enc.decode([t % ORIG_VOCAB for t in src[:30]])
                dst_text = enc.decode([t % ORIG_VOCAB for t in dst[:30]])
                pred_text = enc.decode([t.item() % ORIG_VOCAB for t in preds[:30]])
                print(f"\n--- Example {pair_idx} (comp {ci}→{cj}) ---")
                print(f"  src:  {src_text[:100]}...")
                print(f"  dst:  {dst_text[:100]}...")
                print(f"  pred: {pred_text[:100]}...")
                print(f"  loss={loss:.3f} acc={acc:.3f} ({n_toks} toks)")

    mean_loss = np.mean(all_losses)
    mean_acc = np.mean(all_accs)
    print(f"\n{'='*50}")
    print(f"Translation eval ({len(all_losses)} pairs):")
    print(f"  Loss: {mean_loss:.4f} (ppl {math.exp(mean_loss):.2f})")
    print(f"  Accuracy: {mean_acc:.4f}")


if __name__ == "__main__":
    main()
