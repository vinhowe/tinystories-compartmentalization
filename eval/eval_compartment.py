"""Evaluate per-compartment loss for a compartmentalized model."""

import argparse
import math
import numpy as np
import torch
from model import LLaMANano, ModelConfig
from data.data_compartment import MemmapDataset32, DATA_DIR
import os


def eval_compartment(model, data, compartment_idx, orig_vocab, seq_len, device, n_seqs=500, batch_size=16):
    """Evaluate loss on sequences from a specific compartment."""
    chunk_size = seq_len + 1
    lo = compartment_idx * orig_vocab
    hi = lo + orig_vocab

    # Find sequences belonging to this compartment (first token falls in [lo, hi))
    losses = []
    batch_x, batch_y = [], []
    count = 0

    for i in range(len(data)):
        x, y = data[i]
        # Check if this sequence belongs to this compartment
        if lo <= x[0] < hi:
            batch_x.append(x)
            batch_y.append(y)
            if len(batch_x) == batch_size:
                bx = torch.tensor(np.stack(batch_x), dtype=torch.long, device=device)
                by = torch.tensor(np.stack(batch_y), dtype=torch.long, device=device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(bx)
                    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1))
                losses.append(loss.item())
                batch_x, batch_y = [], []
                count += batch_size
                if count >= n_seqs:
                    break

    # Handle remainder
    if batch_x and count < n_seqs:
        bx = torch.tensor(np.stack(batch_x), dtype=torch.long, device=device)
        by = torch.tensor(np.stack(batch_y), dtype=torch.long, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(bx)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1))
        losses.append(loss.item())

    return sum(losses) / len(losses) if losses else float("inf")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=str)
    p.add_argument("--c", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--n_seqs", type=int, default=500, help="sequences per compartment to eval")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = ModelConfig(**ckpt["config"])
    model = LLaMANano(config).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    orig_vocab = 50257
    val_bin = os.path.join(DATA_DIR, f"valid_{args.seq_len}_c{args.c}.bin")
    val_ds = MemmapDataset32(val_bin, args.seq_len)

    print(f"Model: vocab={config.vocab_size}, c={args.c}")
    print(f"Evaluating {args.n_seqs} sequences per compartment...")
    print(f"{'Compartment':>12} {'Val Loss':>10} {'PPL':>10}")
    print("-" * 36)

    all_losses = []
    for i in range(args.c):
        loss = eval_compartment(model, val_ds, i, orig_vocab, args.seq_len, args.device, args.n_seqs)
        ppl = math.exp(loss)
        all_losses.append(loss)
        print(f"{'comp_' + str(i):>12} {loss:10.4f} {ppl:10.2f}")

    avg = sum(all_losses) / len(all_losses)
    print("-" * 36)
    print(f"{'average':>12} {avg:10.4f} {math.exp(avg):10.2f}")


if __name__ == "__main__":
    main()
