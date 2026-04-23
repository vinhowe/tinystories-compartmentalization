"""Train compartmentalized TinyStories with InfoNCE alignment loss.

Positive pairs: same sentence in two different compartment tokenizations.
Negatives: different sentences in the other compartment.

InfoNCE is computed at a middle layer's mean-pooled hidden states.
For each micro-batch, we take n_infonce sentences, create their versions
in two random compartments, and compute InfoNCE across those pairs.
"""

import os
import sys
import time
import math
import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from model import LLaMANano, ModelConfig
from data.data_compartment import prepare_compartmentalized, MemmapDataset32
from data.data import DATA_DIR
from data.data_variant_tokenizer import (VariantTokenizerDataset,
                                     prepare_variant_tokenized,
                                     expand_sequence)


ORIG_VOCAB = 50257


def parse_args():
    p = argparse.ArgumentParser()
    # Compartmentalization
    p.add_argument("--c", type=int, default=8, help="number of compartments")
    # InfoNCE
    p.add_argument("--infonce_lambda", type=float, default=1.0, help="InfoNCE loss weight")
    p.add_argument("--infonce_layer", type=int, default=3, help="layer for hidden state extraction (0-indexed, -1=after norm)")
    p.add_argument("--infonce_n", type=int, default=32, help="sentences per InfoNCE batch")
    p.add_argument("--infonce_tau", type=float, default=0.1, help="temperature")
    p.add_argument("--infonce_every", type=int, default=1, help="compute InfoNCE every N grad accum steps")
    # Model
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=512)
    # Init
    p.add_argument("--tie_init", action="store_true", help="copy comp 0 embedding init to all other compartments")
    # Variant tokenizer
    p.add_argument("--variant_tokenizer", action="store_true", help="use merge-dropping tokenizer variants")
    p.add_argument("--target_expansion", type=float, default=1.5, help="target expansion ratio for variant tokenizers")
    p.add_argument("--expansion_lo", type=float, default=None, help="low end of expansion range")
    p.add_argument("--expansion_hi", type=float, default=None, help="high end of expansion range")
    # Training
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--warmup_frac", type=float, default=0.02)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # Logging / saving
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--eval_interval", type=int, default=200)
    p.add_argument("--eval_steps", type=int, default=20)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--wandb_project", type=str, default="tinystories-compartment")
    p.add_argument("--wandb_name", type=str, default=None)
    return p.parse_args()


def get_lr(step, warmup_steps, max_steps, lr, min_lr):
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


@torch.no_grad()
def eval_loss(model, val_loader, eval_steps, device, ctx):
    model.eval()
    losses = []
    val_iter = iter(val_loader)
    for _ in range(eval_steps):
        try:
            x, y = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            x, y = next(val_iter)
        x, y = x.to(device), y.to(device)
        with ctx:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def collate(batch):
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    y = torch.from_numpy(np.stack([b[1] for b in batch]))
    return x, y


class OriginalDataPool:
    """Pool of original (un-compartmentalized) sequences for InfoNCE pairs."""

    def __init__(self, seq_len, variant_ds=None):
        src = os.path.join(DATA_DIR, f"train_{seq_len}.bin")
        self.data = np.memmap(src, dtype=np.uint16, mode="r")
        self.chunk_size = seq_len + 1
        self.seq_len = seq_len
        self.n_seqs = len(self.data) // self.chunk_size
        self.variant_ds = variant_ds  # if set, use variant tokenizer expansion

    def sample_pairs(self, n, ci, cj, rng):
        """Sample n original sequences, return them in two compartment versions.
        Returns: (x_ci, x_cj) each of shape (n, seq_len).

        If variant_ds is set, applies merge-dropping expansion + truncation.
        Otherwise, just offsets token IDs.
        """
        seq_len = self.seq_len
        idxs = rng.integers(0, self.n_seqs, size=n)
        x_ci = np.zeros((n, seq_len), dtype=np.int64)
        x_cj = np.zeros((n, seq_len), dtype=np.int64)

        for i, idx in enumerate(idxs):
            start = idx * self.chunk_size
            orig = self.data[start:start + seq_len].astype(np.int64)

            if self.variant_ds is not None:
                # Expand with each compartment's merge drops
                exp_ci = expand_sequence(orig.tolist(),
                                          self.variant_ds.expansion_caches[ci])
                exp_cj = expand_sequence(orig.tolist(),
                                          self.variant_ds.expansion_caches[cj])
                # Offset and truncate/pad
                for arr, exp, c in [(x_ci, exp_ci, ci), (x_cj, exp_cj, cj)]:
                    exp_offset = [t + c * ORIG_VOCAB for t in exp]
                    if len(exp_offset) >= seq_len:
                        arr[i] = exp_offset[:seq_len]
                    else:
                        eos = 50256 + c * ORIG_VOCAB
                        arr[i, :len(exp_offset)] = exp_offset
                        arr[i, len(exp_offset):] = eos
            else:
                x_ci[i] = orig + ci * ORIG_VOCAB
                x_cj[i] = orig + cj * ORIG_VOCAB

        return x_ci, x_cj


def masked_mean_pool(hiddens, x, eos_tokens=None):
    """Mean-pool hidden states, excluding padding (zero) and EOS tokens."""
    mask = (x != 0)  # (B, T) — exclude padding
    if eos_tokens is not None:
        for eos in eos_tokens:
            mask = mask & (x != eos)
    mask_f = mask.float().unsqueeze(-1)  # (B, T, 1)
    pooled = (hiddens * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
    return pooled


def compute_infonce(model_raw, x_a, x_b, layer_idx, tau, device, ctx):
    """Compute InfoNCE loss between paired sequences at a given layer.

    x_a, x_b: (n, seq_len) — same content, different compartment tokens.
    Positives: x_a[i] <-> x_b[i].
    Negatives: x_a[i] <-> x_b[j] for j != i.
    """
    n = x_a.shape[0]

    # Forward both through model to extract middle-layer hidden states
    x_both = torch.cat([x_a, x_b], dim=0).to(device)  # (2n, seq_len)

    model_raw._capture_layer = layer_idx
    with ctx:
        _, hiddens = model_raw(x_both)  # hiddens: (2n, seq_len, dim)
    model_raw._capture_layer = None

    # Mean-pool over sequence length, masking padding
    reps = masked_mean_pool(hiddens.float(), x_both)  # (2n, dim)
    reps = F.normalize(reps, dim=-1)

    reps_a = reps[:n]  # (n, dim)
    reps_b = reps[n:]  # (n, dim)

    # InfoNCE: for each anchor in A, positive is same index in B
    sim = (reps_a @ reps_b.t()) / tau  # (n, n)
    labels = torch.arange(n, device=device)
    loss = F.cross_entropy(sim, labels)
    return loss


def main():
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = f"out_c{args.c}_infonce"

    # DDP setup
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        master = rank == 0
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = torch.device("cuda:0")
        master = True

    if master:
        os.makedirs(args.out_dir, exist_ok=True)

    torch.manual_seed(42 + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Data
    variant_ds = None
    if args.variant_tokenizer:
        if master:
            train_base, valid_base = prepare_variant_tokenized(args.c, args.seq_len)
        if ddp:
            dist.barrier()
        if not master:
            train_base, valid_base = prepare_variant_tokenized(args.c, args.seq_len)
        from train.train_utils import variant_kwargs
        vkw = variant_kwargs(args)
        train_ds = VariantTokenizerDataset(train_base, args.c, args.seq_len, **vkw)
        valid_ds = VariantTokenizerDataset(valid_base, args.c, args.seq_len, **vkw)
        variant_ds = train_ds  # keep reference for InfoNCE pair generation
        if master:
            stats = train_ds.get_expansion_stats(200)
            ratios = [stats[c]['expansion_ratio'] for c in range(args.c)]
            print(f"Variant tokenizer: target={args.target_expansion}x, "
                  f"actual={min(ratios):.3f}-{max(ratios):.3f}x")
    else:
        if master:
            train_bin, valid_bin = prepare_compartmentalized(args.c, args.seq_len)
        if ddp:
            dist.barrier()
        if not master:
            train_bin, valid_bin = prepare_compartmentalized(args.c, args.seq_len)
        train_ds = MemmapDataset32(train_bin, args.seq_len)
        valid_ds = MemmapDataset32(valid_bin, args.seq_len)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if ddp else None
    val_sampler = DistributedSampler(valid_ds, num_replicas=world_size, rank=rank, shuffle=False) if ddp else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler,
                              shuffle=(train_sampler is None), num_workers=4, pin_memory=True,
                              collate_fn=collate, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(valid_ds, batch_size=args.batch_size, sampler=val_sampler,
                            shuffle=False, num_workers=2, pin_memory=True,
                            collate_fn=collate, drop_last=True, persistent_workers=True)

    # InfoNCE data pool
    orig_pool = OriginalDataPool(args.seq_len, variant_ds=variant_ds)
    infonce_rng = np.random.default_rng(42 + rank * 1000)

    # Steps
    steps_per_epoch = len(train_ds) // (args.batch_size * world_size * args.grad_accum)
    max_steps = steps_per_epoch * args.epochs
    warmup_steps = int(max_steps * args.warmup_frac)

    # Model
    vocab_size = args.c * ORIG_VOCAB + args.c  # +c for per-compartment TRANS tokens
    if args.infonce_lambda > 0:
        vocab_size += 0  # no extra tokens needed for InfoNCE
    config = ModelConfig(
        vocab_size=vocab_size,
        dim=args.dim, n_layers=args.n_layers, n_heads=args.n_heads,
        max_seq_len=args.seq_len,
    )
    model = LLaMANano(config).to(device)

    if args.tie_init:
        with torch.no_grad():
            emb = model.tok_emb.weight
            base = emb[:ORIG_VOCAB].clone()
            for i in range(1, args.c):
                emb[i * ORIG_VOCAB:(i + 1) * ORIG_VOCAB] = base
        if master:
            print(f"Tied embedding init: copied comp 0 to comps 1-{args.c - 1}")

    if master:
        n_params = model.count_params()
        print(f"Compartments: c={args.c}, vocab_size={vocab_size}")
        print(f"Model: {n_params / 1e6:.1f}M params")
        print(f"Training: {max_steps} steps ({args.epochs} epoch), warmup={warmup_steps}")
        print(f"InfoNCE: lambda={args.infonce_lambda}, layer={args.infonce_layer}, "
              f"n={args.infonce_n}, tau={args.infonce_tau}, every={args.infonce_every}")
        if args.wandb_name is None:
            args.wandb_name = f"infonce_c{args.c}_l{args.infonce_lambda}_L{args.infonce_layer}"
        wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))

    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    if ddp:
        model = DDP(model, device_ids=[local_rank])
    raw_model = model.module if ddp else model

    # Optimizer
    param_groups = [
        {"params": [p for n, p in raw_model.named_parameters() if p.dim() >= 2], "weight_decay": args.weight_decay},
        {"params": [p for n, p in raw_model.named_parameters() if p.dim() < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(args.beta1, args.beta2), fused=True)

    # Training loop
    train_iter = iter(train_loader)
    epoch = 0
    model.train()
    t0 = time.time()

    for step in range(max_steps):
        lr = get_lr(step, warmup_steps, max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        infonce_accum = 0.0

        for micro_step in range(args.grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            if ddp:
                sync_context = model.no_sync() if micro_step < args.grad_accum - 1 else nullcontext()
            else:
                sync_context = nullcontext()

            with sync_context:
                with ctx:
                    logits = model(x)
                    ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

                # InfoNCE auxiliary loss
                if args.infonce_lambda > 0 and micro_step % args.infonce_every == 0:
                    ci = int(infonce_rng.integers(0, args.c))
                    cj = int(infonce_rng.integers(0, args.c - 1))
                    if cj >= ci:
                        cj += 1
                    x_ci, x_cj = orig_pool.sample_pairs(args.infonce_n, ci, cj, infonce_rng)
                    x_ci_t = torch.from_numpy(x_ci).to(device)
                    x_cj_t = torch.from_numpy(x_cj).to(device)
                    nce = compute_infonce(raw_model, x_ci_t, x_cj_t,
                                          args.infonce_layer, args.infonce_tau, device, ctx)
                    loss = (ce_loss + args.infonce_lambda * nce) / args.grad_accum
                    infonce_accum += nce.item() / args.grad_accum
                else:
                    loss = ce_loss / args.grad_accum

                loss.backward()
                loss_accum += ce_loss.item() / args.grad_accum

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # Logging
        if master and (step % args.log_interval == 0 or step == max_steps - 1):
            t1 = time.time()
            dt = t1 - t0
            toks = args.batch_size * world_size * args.grad_accum * args.seq_len * args.log_interval / dt if step > 0 else 0
            pct = 100 * (step + 1) / max_steps
            nce_str = f" | nce {infonce_accum:.4f}" if args.infonce_lambda > 0 else ""
            print(f"step {step:>6d}/{max_steps} ({pct:5.1f}%) | loss {loss_accum:.4f}{nce_str} | lr {lr:.2e} | {toks:.0f} tok/s | {dt:.1f}s")
            log_d = {"train/loss": loss_accum, "train/lr": lr, "train/tok_per_s": toks}
            if args.infonce_lambda > 0:
                log_d["train/infonce"] = infonce_accum
            wandb.log(log_d, step=step)
            t0 = t1

        # Eval
        if step % args.eval_interval == 0 or step == max_steps - 1:
            val_loss = eval_loss(raw_model, val_loader, args.eval_steps, device, ctx)
            if master:
                print(f"  → val_loss {val_loss:.4f} (ppl {math.exp(val_loss):.2f})")
                wandb.log({"eval/val_loss": val_loss, "eval/val_ppl": math.exp(val_loss)}, step=step)
            model.train()

        # Save
        if master and (step > 0 and step % args.save_interval == 0 or step == max_steps - 1):
            ckpt = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step + 1,
                "config": config.__dict__,
                "args": vars(args),
                "val_loss": val_loss if "val_loss" in dir() else None,
            }
            path = os.path.join(args.out_dir, f"ckpt_{step:06d}.pt")
            torch.save(ckpt, path)
            print(f"  → saved {path}")

    if master:
        wandb.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
