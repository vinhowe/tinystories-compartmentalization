"""Compute per-checkpoint gradient cosine similarity for all conditions.

Saves results to grad_cosine_data.json. Plot separately.
"""

import torch
import torch.nn.functional as F
import glob
import numpy as np
import json
import os
import sys

from model import LLaMANano, ModelConfig
from data.data_variant_tokenizer import (VariantTokenizerDataset, prepare_variant_tokenized,
                                     expand_sequence)
from data.data import DATA_DIR

ORIG_VOCAB = 50257


def measure_grad_cosine(model_path, var_ds, c, base_eval_path, seq_len, device,
                         n_per_comp=80, include_emb=False):
    """Load checkpoint, compute pairwise gradient cosine across compartments."""
    base_data = np.memmap(base_eval_path, dtype=np.uint16, mode='r')
    chunk_size = seq_len + 1

    ck = torch.load(model_path, map_location='cpu', weights_only=False, mmap=True)
    config = ModelConfig(**ck['config'])
    model = LLaMANano(config).to(device)
    model.load_state_dict(ck['model'])
    step = ck.get('step', 0)
    val_loss = ck.get('val_loss', None)

    grads = []
    for comp in range(c):
        model.zero_grad()
        cache = var_ds.expansion_caches[comp] if var_ds else {}
        count = 0
        for i in range(comp, n_per_comp * c * 2, c):
            start = i * chunk_size
            if start + chunk_size > len(base_data):
                break
            base = base_data[start:start + chunk_size].astype(np.int64)
            if var_ds:
                exp = expand_sequence(base.tolist(), cache)
                exp = [t + comp * ORIG_VOCAB for t in exp]
            else:
                exp = (base + comp * ORIG_VOCAB).tolist()
            exp = exp[:seq_len + 1]
            if len(exp) < 2:
                continue
            x = torch.zeros(1, seq_len, dtype=torch.long, device=device)
            y = torch.zeros(1, seq_len, dtype=torch.long, device=device)
            L = min(len(exp) - 1, seq_len)
            x[0, :L] = torch.tensor(exp[:L])
            y[0, :L] = torch.tensor(exp[1:L + 1])
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            count += 1
            if count >= n_per_comp:
                break

        g = []
        for name, p in model.named_parameters():
            if p.grad is not None:
                if not include_emb and 'tok_emb' in name:
                    continue
                g.append(p.grad.flatten())
        grads.append(torch.cat(g).float() if g else None)

    sims = []
    for i in range(c):
        if grads[i] is None: continue
        for j in range(i + 1, c):
            if grads[j] is None: continue
            sims.append(F.cosine_similarity(
                grads[i].unsqueeze(0), grads[j].unsqueeze(0)).item())

    del model, ck
    torch.cuda.empty_cache()

    return {
        'step': step,
        'val_loss': float(val_loss) if val_loss is not None else None,
        'grad_cosine': float(np.mean(sims)) if sims else None,
        'n_pairs': len(sims),
    }


def main():
    device = torch.device('cuda:0')
    seq_len = 512
    base_eval = os.path.join(DATA_DIR, f'valid_{seq_len}.bin')
    base_train = os.path.join(DATA_DIR, f'train_{seq_len}.bin')

    # Define all conditions
    conditions = {}

    # Baselines c=2..10
    for c in range(2, 11):
        if c == 8:
            d = "out_c8_var_baseline_v2"
        else:
            d = f"out_c{c}_var_baseline"
        if os.path.exists(d):
            conditions[f'c{c}_var_baseline'] = (d, c, True)

    # c=8 interventions
    interventions = [
        ('c8_var_infonce_l1', 'out_c8_var_infonce_l1', 8),
        ('c8_var_infonce_l10', 'out_c8_var_infonce_l10', 8),
        ('c8_var_tied', 'out_c8_var_tied', 8),
        ('c8_var_tied_infonce', 'out_c8_var_tied_infonce', 8),
        ('c8_var_trans50_w5_v2', 'out_c8_var_trans50_w5_v2', 8),
        ('c8_var_trans10_w1_v2', 'out_c8_var_trans10_w1_v2', 8),
        ('c8_var_ident2_notok_w1', 'out_c8_var_ident2_notok', 8),
        ('c8_var_cont2_notok_w1', 'out_c8_var_cont2_notok', 8),
        ('c8_var_altident2', 'out_c8_var_altident2', 8),
    ]
    for name, d, c in interventions:
        if os.path.exists(d):
            conditions[name] = (d, c, True)

    # Load existing results if any
    out_path = 'grad_cosine_data.json'
    if os.path.exists(out_path):
        with open(out_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    for cond_name, (cond_dir, c, is_var) in conditions.items():
        ckpts = sorted(glob.glob(f"{cond_dir}/ckpt_*.pt"))
        ckpts = ckpts[::3]  # every 3rd
        if not ckpts:
            print(f"  {cond_name}: no checkpoints")
            continue

        # Skip if already computed
        if cond_name in all_results and len(all_results[cond_name]) >= len(ckpts):
            print(f"  {cond_name}: already computed ({len(all_results[cond_name])} points)")
            continue

        var_ds = VariantTokenizerDataset(base_train, c, seq_len,
                                          target_expansion=1.5) if is_var else None

        points = []
        for ckpt_path in ckpts:
            result = measure_grad_cosine(ckpt_path, var_ds, c, base_eval,
                                          seq_len, device)
            points.append(result)
            print(f"  {cond_name} step {result['step']}: "
                  f"grad_cos={result['grad_cosine']:.4f}", flush=True)

        all_results[cond_name] = points

        # Save incrementally
        with open(out_path, 'w') as f:
            json.dump(all_results, f, indent=2)

    print(f"\nSaved {len(all_results)} conditions to {out_path}")


if __name__ == "__main__":
    main()
