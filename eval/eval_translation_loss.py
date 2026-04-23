"""Evaluate translation loss on val split for all conditions.

For each checkpoint, generate translation pairs from val data and measure
loss on the second half (predicting comp B given comp A).

Saves results to figures/translation_eval_data.json.
"""

import torch
import torch.nn.functional as F
import glob
import numpy as np
import json
import os

from model import LLaMANano, ModelConfig
from data.data_variant_tokenizer import (VariantTokenizerDataset, prepare_variant_tokenized,
                                     expand_sequence)
from data.data import DATA_DIR

ORIG_VOCAB = 50257


def eval_translation_loss(model, var_ds, base_val_path, c, seq_len, device,
                           n_pairs=200):
    """Generate translation pairs from val data, measure second-half loss."""
    model.eval()
    base_data = np.memmap(base_val_path, dtype=np.uint16, mode='r')
    chunk_size = seq_len + 1
    n_seqs = len(base_data) // chunk_size
    rng = np.random.default_rng(42)

    losses = []
    with torch.no_grad():
        for _ in range(n_pairs):
            idx = rng.integers(0, n_seqs)
            start = idx * chunk_size
            orig = base_data[start:start + seq_len].astype(np.int64)

            ci, cj = rng.choice(c, size=2, replace=False)
            ci, cj = int(ci), int(cj)

            # Expand both halves
            exp_i = expand_sequence(orig.tolist(), var_ds.expansion_caches[ci])
            exp_j = expand_sequence(orig.tolist(), var_ds.expansion_caches[cj])

            # Fit both into seq_len
            content_budget = seq_len
            # Walk forward
            n_base = 0
            li = lj = 0
            while n_base < len(orig):
                tok = int(orig[n_base])
                ai = len(var_ds.expansion_caches[ci].get(tok, [tok]))
                aj = len(var_ds.expansion_caches[cj].get(tok, [tok]))
                if li + ai + lj + aj > content_budget:
                    break
                li += ai; lj += aj; n_base += 1

            exp_i = expand_sequence(orig[:n_base].tolist(), var_ds.expansion_caches[ci])
            exp_j = expand_sequence(orig[:n_base].tolist(), var_ds.expansion_caches[cj])
            src = [t + ci * ORIG_VOCAB for t in exp_i]
            dst = [t + cj * ORIG_VOCAB for t in exp_j]

            full = src + dst
            if len(full) < 2:
                continue
            if len(full) > seq_len + 1:
                full = full[:seq_len + 1]

            x = torch.zeros(1, seq_len, dtype=torch.long, device=device)
            y = torch.zeros(1, seq_len, dtype=torch.long, device=device)
            L = min(len(full) - 1, seq_len)
            x[0, :L] = torch.tensor(full[:L])
            y[0, :L] = torch.tensor(full[1:L + 1])

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)

            # Loss on second half only
            second_start = len(src)
            if second_start >= L:
                continue
            second_logits = logits[0, second_start - 1:L - 1]
            second_targets = y[0, second_start - 1:L - 1]
            if second_logits.shape[0] == 0:
                continue

            loss = F.cross_entropy(second_logits.float(), second_targets).item()
            losses.append(loss)

    return float(np.mean(losses)) if losses else None


def main():
    device = torch.device('cuda:0')
    seq_len = 512
    base_val = os.path.join(DATA_DIR, f'valid_{seq_len}.bin')
    base_train = os.path.join(DATA_DIR, f'train_{seq_len}.bin')

    # All conditions to evaluate
    conditions = {}

    # Baselines
    conditions['c8_var_baseline'] = ('out_c8_var_baseline_v2', 8)
    conditions['c1_var_baseline'] = ('out_c1_var_baseline', 1)

    # Translation runs
    for ratio in ['10', '25', '50', '75']:
        for w in ['w1', 'w5', 'w10']:
            d = f'out_c8_var_trans{ratio}_{w}_v2'
            if os.path.exists(d):
                conditions[f'trans{ratio}_{w}'] = (d, 8)

    # Cont2 runs
    for ratio in ['10', '25', '50', '75']:
        for w in ['w1', 'w5', 'w10']:
            d = f'out_c8_var_cont2_{ratio}_{w}'
            if os.path.exists(d):
                conditions[f'cont2_{ratio}_{w}'] = (d, 8)

    # InfoNCE
    for lam in ['l001', 'l003', 'l01', 'l03', 'l1', 'l3', 'l10']:
        d = f'out_c8_var_infonce_{lam}'
        if os.path.exists(d):
            conditions[f'infonce_{lam}'] = (d, 8)

    # Tied
    conditions['tied'] = ('out_c8_var_tied', 8)
    conditions['tied_infonce'] = ('out_c8_var_tied_infonce', 8)

    out_path = 'figures/translation_eval_data.json'
    if os.path.exists(out_path):
        with open(out_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    for cond_name, (cond_dir, c) in conditions.items():
        if c == 1:
            continue  # can't do translation eval on c=1

        ckpts = sorted(glob.glob(f"{cond_dir}/ckpt_*.pt"))
        ckpts = ckpts[::3]  # every 3rd
        if not ckpts:
            continue

        if cond_name in all_results and len(all_results[cond_name]) >= len(ckpts):
            print(f"  {cond_name}: already computed")
            continue

        var_ds = VariantTokenizerDataset(base_train, c, seq_len, target_expansion=1.5)

        points = []
        for ckpt_path in ckpts:
            ck = torch.load(ckpt_path, map_location='cpu', weights_only=False, mmap=True)
            config = ModelConfig(**ck['config'])
            model = LLaMANano(config).to(device)
            model.load_state_dict(ck['model'])
            step = ck.get('step', 0)
            val_loss = ck.get('val_loss', None)

            trans_loss = eval_translation_loss(model, var_ds, base_val, c, seq_len, device)

            points.append({
                'step': step,
                'val_loss': float(val_loss) if val_loss else None,
                'trans_loss': float(trans_loss) if trans_loss else None,
            })
            print(f"  {cond_name} step {step}: val={val_loss:.4f} trans={trans_loss:.4f}",
                  flush=True)

            del model, ck
            torch.cuda.empty_cache()

        all_results[cond_name] = points
        with open(out_path, 'w') as f:
            json.dump(all_results, f, indent=2)

    print(f"\nSaved {len(all_results)} conditions to {out_path}")


if __name__ == "__main__":
    main()
