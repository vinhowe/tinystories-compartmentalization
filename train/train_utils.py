"""Shared training utilities across all training scripts."""

import os
import math
import time
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import wandb

from model import LLaMANano, ModelConfig

ORIG_VOCAB = 50257


def add_common_args(p):
    """Add args shared across all training scripts."""
    # Compartmentalization
    p.add_argument("--c", type=int, default=8, help="number of compartments")
    # Model
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=512)
    # Init
    p.add_argument("--tie_init", action="store_true",
                   help="copy comp 0 embedding init to all other compartments")
    # Variant tokenizer
    p.add_argument("--variant_tokenizer", action="store_true",
                   help="use merge-dropping tokenizer variants")
    p.add_argument("--target_expansion", type=float, default=1.5,
                   help="target expansion ratio for variant tokenizers (uniform)")
    p.add_argument("--expansion_lo", type=float, default=None,
                   help="low end of expansion range (overrides target_expansion)")
    p.add_argument("--expansion_hi", type=float, default=None,
                   help="high end of expansion range")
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
    return p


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
            batch = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            batch = next(val_iter)
        x, y = batch[0].to(device), batch[1].to(device)
        with ctx:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def variant_kwargs(args):
    """Get kwargs for VariantTokenizerDataset from parsed args."""
    if args.expansion_lo is not None and args.expansion_hi is not None:
        return {"expansion_range": (args.expansion_lo, args.expansion_hi)}
    return {"target_expansion": args.target_expansion}


def build_model(args, vocab_size, device):
    """Build model, apply tied init if requested."""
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
        print(f"Tied embedding init: copied comp 0 to comps 1-{args.c - 1}")

    return model, config


def build_optimizer(model, args):
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if p.dim() >= 2],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.dim() < 2],
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=args.lr,
                              betas=(args.beta1, args.beta2), fused=True)


def save_checkpoint(model, optimizer, step, config, args, val_loss, out_dir):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step + 1,
        "config": config.__dict__,
        "args": vars(args),
        "val_loss": val_loss,
    }
    path = os.path.join(out_dir, f"ckpt_{step:06d}.pt")
    torch.save(ckpt, path)
    print(f"  → saved {path}")
