"""Train compartmentalized model with variant tokenizer + translation pairs.

Translation pairs show the same story tokenized in two compartments.
The model learns from next-token prediction on both halves, with an optional
weight multiplier on the second (target) half.
"""

import os
import time
import math
import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

import wandb

from train.train_utils import (add_common_args, get_lr, eval_loss, build_model,
                          build_optimizer, save_checkpoint, ORIG_VOCAB)
from data.data import DATA_DIR
from data.data_variant_tokenizer import (VariantTokenizerDataset,
                                     prepare_variant_tokenized,
                                     expand_sequence)
from data.data_variant_translation import (VariantTranslationMixDataset,
                                       collate_translation)
from data.data_compartment import prepare_compartmentalized, MemmapDataset32
from data.data_translation import TranslationMixDataset, collate_translation as collate_trans_offset
from torch.utils.data import DataLoader


def parse_args():
    p = argparse.ArgumentParser()
    p = add_common_args(p)
    p.add_argument("--trans_ratio", type=float, default=0.1,
                   help="fraction of data that is translation pairs")
    p.add_argument("--trans_weight", type=float, default=1.0,
                   help="loss weight multiplier for second half of translation pairs")
    p.add_argument("--trans_mode", type=str, default="identical",
                   choices=["identical", "continuation"],
                   help="identical=same content repeated, continuation=story split across compartments")
    p.add_argument("--trans_n_comps", type=int, default=2,
                   help="number of compartments per translation example")
    p.add_argument("--use_trans_tokens", action="store_true",
                   help="insert per-compartment TRANS tokens at compartment boundaries")
    p.add_argument("--trans_n_switches", type=int, default=2,
                   help="number of compartment segments (2=one switch, 4=three switches, etc.)")
    p.add_argument("--trans_alt_ident", action="store_true",
                   help="alternating identical: each word repeated in both compartments")
    p.add_argument("--shared_tokenization", action="store_true",
                   help="in translation data, use comp 0's tokenization for all compartments")
    p.add_argument("--random_baseline", action="store_true",
                   help="replace trans_ratio fraction with real stories randomly assigned to compartments")
    p.add_argument("--random_expand", action="store_true",
                   help="with --random_baseline --variant_tokenizer, apply variant expansion (default: offset only)")
    p.add_argument("--randmix_n_comps", type=int, default=None,
                   help="number of compartments to sample per randmix example (default: all c)")
    p.add_argument("--randmix_alternate", action="store_true",
                   help="alternate compartments (1,2,1,2...) instead of random per word/token")
    return p.parse_args()


_enc_cache = None
def _get_enc():
    global _enc_cache
    if _enc_cache is None:
        import tiktoken
        _enc_cache = tiktoken.get_encoding("gpt2")
    return _enc_cache


def collate_normal(batch):
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    y = torch.from_numpy(np.stack([b[1] for b in batch]))
    return x, y


def main():
    args = parse_args()
    if args.out_dir is None:
        vt = "var_" if args.variant_tokenizer else ""
        args.out_dir = f"out_c{args.c}_{vt}trans{int(args.trans_ratio*100)}_w{int(args.trans_weight)}"

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out_dir, exist_ok=True)

    # Data
    orig_bin = os.path.join(DATA_DIR, f"train_{args.seq_len}.bin")
    orig_val_bin = os.path.join(DATA_DIR, f"valid_{args.seq_len}.bin")

    train_var_ds = None
    if args.variant_tokenizer:
        train_base, valid_base = prepare_variant_tokenized(args.c, args.seq_len)
        from train.train_utils import variant_kwargs
        vkw = variant_kwargs(args)
        train_var_ds = VariantTokenizerDataset(train_base, args.c, args.seq_len, **vkw)
        valid_var_ds = VariantTokenizerDataset(valid_base, args.c, args.seq_len, **vkw)
        train_ds = VariantTranslationMixDataset(
            train_var_ds, orig_bin, args.seq_len, trans_ratio=args.trans_ratio,
            trans_mode=args.trans_mode, trans_n_comps=args.trans_n_comps,
            use_trans_tokens=args.use_trans_tokens,
            trans_n_switches=args.trans_n_switches,
            trans_alt_ident=args.trans_alt_ident,
            shared_tokenization=args.shared_tokenization)
        # Validation: no translation, just normal variant-tokenized data
        valid_ds = valid_var_ds
        vocab_size = train_ds.vocab_size

        stats = train_var_ds.get_expansion_stats(200)
        ratios = [stats[c]['expansion_ratio'] for c in range(args.c)]
        print(f"Variant tokenizer: target={args.target_expansion}x, "
              f"actual={min(ratios):.3f}-{max(ratios):.3f}x")
    else:
        comp_train, comp_valid = prepare_compartmentalized(args.c, args.seq_len)
        train_ds = TranslationMixDataset(
            comp_train, orig_bin, args.c, args.seq_len, trans_ratio=args.trans_ratio)
        valid_ds = MemmapDataset32(comp_valid, args.seq_len)
        vocab_size = train_ds.vocab_size

    # Use translation collate for train (returns x, y, w), normal for val
    use_trans_collate = args.trans_ratio > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True,
                              persistent_workers=True,
                              collate_fn=collate_translation if use_trans_collate else collate_normal)
    val_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True, drop_last=True,
                            persistent_workers=True, collate_fn=collate_normal)

    steps_per_epoch = len(train_ds) // (args.batch_size * args.grad_accum)
    max_steps = steps_per_epoch * args.epochs
    warmup_steps = int(max_steps * args.warmup_frac)

    # Model
    model, config = build_model(args, vocab_size, device)
    raw_model = model

    n_params = model.count_params()
    print(f"Compartments: c={args.c}, vocab_size={vocab_size}")
    print(f"Model: {n_params / 1e6:.1f}M params")
    print(f"Training: {max_steps} steps ({args.epochs} epoch), warmup={warmup_steps}")
    print(f"Translation: ratio={args.trans_ratio}, weight={args.trans_weight}")

    if args.wandb_name is None:
        vt = "var_" if args.variant_tokenizer else ""
        args.wandb_name = f"{vt}trans{int(args.trans_ratio*100)}_w{int(args.trans_weight)}_c{args.c}"
    wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))

    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    optimizer = build_optimizer(model, args)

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
        trans_loss_accum = 0.0
        n_trans_micro = 0

        for micro_step in range(args.grad_accum):
            # Random baseline: real stories with per-word random compartment mixing
            if args.random_baseline and np.random.random() < args.trans_ratio:
                orig_bin = os.path.join(DATA_DIR, f"train_{args.seq_len}.bin")
                orig_data = np.memmap(orig_bin, dtype=np.uint16, mode="r")
                n_orig = len(orig_data) // (args.seq_len + 1)
                idxs = np.random.randint(0, n_orig, size=args.batch_size)
                x_np = np.zeros((args.batch_size, args.seq_len), dtype=np.int64)
                y_np = np.zeros((args.batch_size, args.seq_len), dtype=np.int64)
                enc_local = _get_enc()
                n_comps = args.randmix_n_comps or args.c
                for bi, idx in enumerate(idxs):
                    start = idx * (args.seq_len + 1)
                    chunk = orig_data[start:start + args.seq_len + 1].astype(np.int64).tolist()
                    comp_pool = np.random.choice(args.c, size=n_comps, replace=False)
                    if args.random_expand and train_var_ds is not None:
                        # Split into words, expand each through compartment from pool
                        result = []
                        word = []
                        word_idx = 0
                        for t in chunk:
                            tok_bytes = enc_local.decode_single_token_bytes(t)
                            if tok_bytes[:1] == b' ' and word:
                                if args.randmix_alternate:
                                    c = int(comp_pool[word_idx % n_comps])
                                else:
                                    c = int(np.random.choice(comp_pool))
                                exp = expand_sequence(word, train_var_ds.expansion_caches[c])
                                result.extend(tok + c * ORIG_VOCAB for tok in exp)
                                word = [t]
                                word_idx += 1
                            else:
                                word.append(t)
                        if word:
                            if args.randmix_alternate:
                                c = int(comp_pool[word_idx % n_comps])
                            else:
                                c = int(np.random.choice(comp_pool))
                            exp = expand_sequence(word, train_var_ds.expansion_caches[c])
                            result.extend(tok + c * ORIG_VOCAB for tok in exp)
                        # Truncate/pad
                        if len(result) >= args.seq_len + 1:
                            x_np[bi] = result[:args.seq_len]
                            y_np[bi] = result[1:args.seq_len + 1]
                        else:
                            eos = 50256
                            xlen = min(len(result) - 1, args.seq_len)
                            x_np[bi, :xlen] = result[:xlen]
                            x_np[bi, xlen:] = eos
                            y_np[bi, :xlen] = result[1:xlen + 1]
                            y_np[bi, xlen:] = eos
                    else:
                        # Offset-ID: compartment per token from pool
                        if args.randmix_alternate:
                            comps = np.array([comp_pool[i % n_comps] for i in range(args.seq_len)])
                            comps_y = comps
                        else:
                            comps = np.random.choice(comp_pool, size=args.seq_len)
                            comps_y = np.random.choice(comp_pool, size=args.seq_len)
                        x_np[bi] = np.array(chunk[:args.seq_len]) + comps * ORIG_VOCAB
                        y_np[bi] = np.array(chunk[1:args.seq_len + 1]) + comps_y * ORIG_VOCAB
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)
                w = None
            else:
                try:
                    batch = next(train_iter)
                except StopIteration:
                    epoch += 1
                    train_iter = iter(train_loader)
                    batch = next(train_iter)

                if use_trans_collate:
                    x, y, w = batch
                    x, y, w = x.to(device), y.to(device), w.to(device)
                else:
                    x, y = batch
                    x, y = x.to(device), y.to(device)
                    w = None

            with ctx:
                logits = model(x)
                if w is not None:
                    # Apply per-token weights
                    per_tok_loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)), y.view(-1), reduction='none')
                    per_tok_loss = per_tok_loss.view(x.shape[0], -1)

                    # w: 1.0 = normal, -1.0 = second half (apply multiplier), 0.0 = skip
                    weights = w.clone()
                    weights[w < 0] = args.trans_weight  # replace sentinel with actual weight
                    loss = (per_tok_loss * weights).sum() / weights.sum()

                    # Track second-half translation loss separately (unweighted)
                    trans_mask = (w < 0)
                    if trans_mask.any():
                        trans_loss_accum += (per_tok_loss * trans_mask.float()).sum().item() / trans_mask.float().sum().item() / args.grad_accum
                        n_trans_micro += 1
                else:
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

                loss = loss / args.grad_accum

            loss.backward()
            loss_accum += loss.item()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # Logging
        if step % args.log_interval == 0 or step == max_steps - 1:
            t1 = time.time()
            dt = t1 - t0
            toks = args.batch_size * args.grad_accum * args.seq_len * args.log_interval / dt if step > 0 else 0
            pct = 100 * (step + 1) / max_steps
            trans_str = f" | trans_loss {trans_loss_accum:.4f}" if n_trans_micro > 0 else ""
            print(f"step {step:>6d}/{max_steps} ({pct:5.1f}%) | loss {loss_accum:.4f}{trans_str} | "
                  f"lr {lr:.2e} | {toks:.0f} tok/s | {dt:.1f}s")
            log_d = {"train/loss": loss_accum, "train/lr": lr, "train/tok_per_s": toks}
            if n_trans_micro > 0:
                log_d["train/trans_loss"] = trans_loss_accum
            wandb.log(log_d, step=step)
            t0 = t1

        # Eval
        if step % args.eval_interval == 0 or step == max_steps - 1:
            val_loss = eval_loss(raw_model, val_loader, args.eval_steps, device, ctx)
            print(f"  → val_loss {val_loss:.4f} (ppl {math.exp(val_loss):.2f})")
            wandb.log({"eval/val_loss": val_loss,
                       "eval/val_ppl": math.exp(val_loss)}, step=step)
            model.train()

        # Save
        if step > 0 and step % args.save_interval == 0 or step == max_steps - 1:
            save_checkpoint(raw_model, optimizer, step, config, args, val_loss,
                            args.out_dir)

    wandb.finish()


if __name__ == "__main__":
    main()
