"""Train compartmentalized TinyStories: c disjoint vocab subsets, 1 epoch."""

import os
import sys
import time
import math
import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from model import LLaMANano, ModelConfig
from data.data_compartment import prepare_compartmentalized, MemmapDataset32
from data.data_variant_tokenizer import (VariantTokenizerDataset,
                                     prepare_variant_tokenized)


def parse_args():
    p = argparse.ArgumentParser()
    # Compartmentalization
    p.add_argument("--c", type=int, default=8, help="number of compartments")
    p.add_argument("--cka_lambda", type=float, default=0.0, help="CKA structure matching loss weight")
    p.add_argument("--cka_target", type=str, default="embedding", choices=["embedding", "hidden"], help="where to apply CKA")
    p.add_argument("--cka_layer", type=int, default=3, help="layer for hidden CKA (-1 = final)")
    p.add_argument("--cka_n_tokens", type=int, default=256, help="tokens to subsample per compartment for CKA")
    # Variant tokenizer
    p.add_argument("--variant_tokenizer", action="store_true", help="use merge-dropping tokenizer variants")
    p.add_argument("--target_expansion", type=float, default=1.5, help="target expansion ratio for variant tokenizers")
    p.add_argument("--expansion_lo", type=float, default=None, help="low end of expansion range")
    p.add_argument("--expansion_hi", type=float, default=None, help="high end of expansion range")
    # Init
    p.add_argument("--tie_init", action="store_true", help="copy comp 0 embedding init to all other compartments")
    # Model
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=512)
    # Training
    p.add_argument("--batch_size", type=int, default=16, help="per-GPU batch size (smaller due to large vocab)")
    p.add_argument("--grad_accum", type=int, default=8, help="gradient accumulation steps")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--warmup_frac", type=float, default=0.02, help="fraction of total steps for warmup")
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
    return p.parse_args()


def get_lr(step: int, warmup_steps: int, max_steps: int, lr: float, min_lr: float) -> float:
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
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def collate(batch):
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    y = torch.from_numpy(np.stack([b[1] for b in batch]))
    return x, y


def main():
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = f"out_c{args.c}"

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
        if master:
            stats = train_ds.get_expansion_stats(200)
            ratios = [stats[c]['expansion_ratio'] for c in range(args.c)]
            print(f"Variant tokenizer: target={args.target_expansion}x, "
                  f"actual={min(ratios):.3f}-{max(ratios):.3f}x")
    else:
        prep = prepare_compartmentalized
        if master:
            train_bin, valid_bin = prep(args.c, args.seq_len)
        if ddp:
            dist.barrier()
        if not master:
            train_bin, valid_bin = prep(args.c, args.seq_len)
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

    # Compute total steps for 1 epoch
    steps_per_epoch = len(train_ds) // (args.batch_size * world_size * args.grad_accum)
    max_steps = steps_per_epoch * args.epochs
    warmup_steps = int(max_steps * args.warmup_frac)

    # Model — vocab scaled by c
    orig_vocab = 50257
    vocab_size = args.c * orig_vocab + args.c  # +c for per-compartment TRANS tokens
    config = ModelConfig(
        vocab_size=vocab_size,
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq_len=args.seq_len,
    )
    model = LLaMANano(config).to(device)

    if args.tie_init:
        with torch.no_grad():
            emb = model.tok_emb.weight
            base = emb[:orig_vocab].clone()
            for i in range(1, args.c):
                emb[i * orig_vocab:(i + 1) * orig_vocab] = base
        if master:
            print(f"Tied embedding init: copied comp 0 to comps 1-{args.c - 1}")

    if master:
        n_params = model.count_params()
        n_embed = vocab_size * args.dim
        n_transformer = n_params - n_embed  # transformer body excl embeddings
        # Actually count_params already subtracts lm_head (tied), so n_params includes embedding once
        print(f"Compartments: c={args.c}, vocab_size={vocab_size}")
        print(f"Model: {n_params / 1e6:.1f}M params (embedding: {n_embed / 1e6:.1f}M, transformer body: {(n_params - n_embed) / 1e6:.1f}M)")
        print(f"Training: {max_steps} steps ({args.epochs} epoch), warmup={warmup_steps}")
        print(f"Effective batch: {args.batch_size}x{world_size}x{args.grad_accum} = {args.batch_size * world_size * args.grad_accum}")
        print(f"Dataset: {len(train_ds):,} train, {len(valid_ds):,} val sequences")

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

    # CKA structure matching loss
    def linear_hsic(K, L):
        """HSIC with linear kernel. K, L are gram matrices (n, n)."""
        n = K.shape[0]
        H = torch.eye(n, device=K.device, dtype=K.dtype) - 1.0 / n
        KH = K @ H
        LH = L @ H
        return (KH * LH.T).sum() / ((n - 1) ** 2)

    def compute_cka_loss_embedding(model_ref, c, orig_vocab, n_tokens, device):
        """CKA on embedding distributions: sample random tokens per compartment,
        compare gram matrices. Rotation-invariant, no correspondence assumed."""
        emb = model_ref.tok_emb.weight  # (c * orig_vocab, dim)

        # Sample DIFFERENT random tokens from each compartment
        comp_embs = []
        for i in range(c):
            idx = torch.randint(0, orig_vocab, (n_tokens,), device=device) + i * orig_vocab
            e = emb[idx]  # (n_tokens, dim)
            e = e - e.mean(dim=0, keepdim=True)  # center
            comp_embs.append(e)

        # Pairwise CKA between all compartment pairs
        cka_loss = torch.tensor(0.0, device=device)
        n_pairs = 0
        for i in range(c):
            Ki = comp_embs[i] @ comp_embs[i].T
            hsic_ii = linear_hsic(Ki, Ki)
            for j in range(i + 1, c):
                Kj = comp_embs[j] @ comp_embs[j].T
                hsic_ij = linear_hsic(Ki, Kj)
                hsic_jj = linear_hsic(Kj, Kj)
                denom = torch.sqrt(hsic_ii * hsic_jj).clamp(min=1e-8)
                cka = hsic_ij / denom
                cka_loss = cka_loss + (1.0 - cka)
                n_pairs += 1

        return cka_loss / n_pairs

    def compute_cka_loss_hidden(hiddens, token_ids, c, orig_vocab, n_tokens):
        """CKA on hidden states grouped by compartment."""
        B, T, D = hiddens.shape
        h_flat = hiddens.reshape(-1, D)
        ids_flat = token_ids.reshape(-1)
        comp_ids = ids_flat // orig_vocab

        comp_hiddens = []
        for i in range(c):
            mask = comp_ids == i
            if mask.sum() < 4:
                continue
            h_i = h_flat[mask]
            if h_i.shape[0] > n_tokens:
                idx = torch.randperm(h_i.shape[0], device=h_i.device)[:n_tokens]
                h_i = h_i[idx]
            comp_hiddens.append(h_i)

        if len(comp_hiddens) < 2:
            return torch.tensor(0.0, device=hiddens.device)

        cka_loss = torch.tensor(0.0, device=hiddens.device)
        n_pairs = 0
        for i in range(len(comp_hiddens)):
            hi = comp_hiddens[i] - comp_hiddens[i].mean(dim=0, keepdim=True)
            Ki = hi @ hi.T
            hsic_ii = linear_hsic(Ki, Ki)
            for j in range(i + 1, len(comp_hiddens)):
                hj = comp_hiddens[j] - comp_hiddens[j].mean(dim=0, keepdim=True)
                n_min = min(hi.shape[0], hj.shape[0])
                Ki_s = hi[:n_min] @ hi[:n_min].T
                Kj_s = hj[:n_min] @ hj[:n_min].T
                hsic_ij = linear_hsic(Ki_s, Kj_s)
                hsic_ii_s = linear_hsic(Ki_s, Ki_s)
                hsic_jj_s = linear_hsic(Kj_s, Kj_s)
                denom = torch.sqrt(hsic_ii_s * hsic_jj_s).clamp(min=1e-8)
                cka = hsic_ij / denom
                cka_loss = cka_loss + (1.0 - cka)
                n_pairs += 1

        return cka_loss / max(n_pairs, 1)

    # Training loop
    train_iter = iter(train_loader)
    epoch = 0
    model.train()
    t0 = time.time()

    if master and args.cka_lambda > 0:
        print(f"CKA loss: lambda={args.cka_lambda}, target={args.cka_target}, layer={args.cka_layer}, n_tokens={args.cka_n_tokens}")

    for step in range(max_steps):
        lr = get_lr(step, warmup_steps, max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        cka_loss_accum = 0.0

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
                    if args.cka_lambda > 0:
                        if args.cka_target == "hidden":
                            raw_model._capture_layer = args.cka_layer
                            logits, hiddens = model(x)
                            raw_model._capture_layer = None
                            ce_loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                            c_loss = compute_cka_loss_hidden(hiddens, x, args.c, orig_vocab, args.cka_n_tokens)
                        else:
                            logits = model(x)
                            ce_loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                            c_loss = compute_cka_loss_embedding(raw_model, args.c, orig_vocab, args.cka_n_tokens, device)
                        loss = (ce_loss + args.cka_lambda * c_loss) / args.grad_accum
                        cka_loss_accum += c_loss.item() / args.grad_accum
                    else:
                        logits = model(x)
                        ce_loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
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
            cka_str = f" | cka {cka_loss_accum:.4f}" if args.cka_lambda > 0 else ""
            print(f"step {step:>6d}/{max_steps} ({pct:5.1f}%) | loss {loss_accum:.4f}{cka_str} | lr {lr:.2e} | {toks:.0f} tok/s | {dt:.1f}s")
            t0 = t1

        # Eval — all ranks participate to avoid DDP deadlock
        if step % args.eval_interval == 0 or step == max_steps - 1:
            val_loss = eval_loss(raw_model, val_loader, args.eval_steps, device, ctx)
            if master:
                print(f"  → val_loss {val_loss:.4f} (ppl {math.exp(val_loss):.2f})")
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

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
