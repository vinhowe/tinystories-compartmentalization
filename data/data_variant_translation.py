"""Translation dataset for variant tokenizer compartmentalization.

Like data_translation.py but handles different-length expansions per compartment.
Walks forward from a conservative base token count until the expanded pair
just fills the sequence length.
"""

import os
import numpy as np
import torch

from data.data import DATA_DIR
from data.data_variant_tokenizer import (VariantTokenizerDataset, expand_sequence,
                                     prepare_variant_tokenized)

ORIG_VOCAB = 50257


class VariantTranslationMixDataset:
    """Dataset mixing variant-tokenized sequences with translation pairs.

    Normal sequences: from VariantTokenizerDataset (merge-drop expanded).
    Translation pairs: [TRANS] [story in comp_i expanded] [TRANS] [story in comp_j expanded]
    """

    def __init__(self, variant_ds, original_bin, seq_len=512,
                 trans_ratio=0.1, trans_mode="identical", trans_n_comps=2,
                 use_trans_tokens=True, trans_n_switches=2,
                 trans_alt_ident=False, shared_tokenization=False):
        self.variant_ds = variant_ds
        self.seq_len = seq_len
        self.c = variant_ds.n_compartments
        self.trans_ratio = trans_ratio
        self.trans_mode = trans_mode  # "identical" or "continuation"
        self.trans_n_comps = trans_n_comps
        self.use_trans_tokens = use_trans_tokens
        self.trans_n_switches = trans_n_switches  # number of segments
        self.trans_alt_ident = trans_alt_ident  # word-level alternating identical
        self.shared_tokenization = shared_tokenization  # use comp 0's cache for all
        # Per-compartment TRANS tokens: TRANS_i = c * ORIG_VOCAB + i
        self.trans_tokens = [self.c * ORIG_VOCAB + i for i in range(self.c)]

        # Original data for translation pairs
        chunk_size = seq_len + 1
        self.orig_data = np.memmap(original_bin, dtype=np.uint16, mode="r")
        self.n_orig_seqs = len(self.orig_data) // chunk_size
        self.chunk_size = chunk_size

        self.n_sequences = len(variant_ds)

        # Estimate starting base token count from expansion ratio
        stats = variant_ds.get_expansion_stats(100)
        max_ratio = max(stats[c]['expansion_ratio'] for c in range(self.c))
        # Available content space: seq_len - 2 (two TRANS tokens), split between two halves
        half_space = (seq_len - 2) // 2
        self.base_start = max(10, int(half_space / max_ratio) - 5)

    def __len__(self):
        return self.n_sequences

    @property
    def vocab_size(self):
        return self.c * ORIG_VOCAB + self.c  # +c for per-compartment TRANS tokens

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx * 31337)

        if rng.random() < self.trans_ratio:
            return self._make_translation(rng)
        else:
            return self._make_normal(idx)

    def _make_normal(self, idx):
        x, y = self.variant_ds[idx]
        w = np.ones(self.seq_len, dtype=np.float32)
        return x, y, w

    def _make_translation(self, rng):
        orig_idx = rng.integers(0, self.n_orig_seqs)
        start = orig_idx * self.chunk_size
        orig_full = self.orig_data[start:start + self.chunk_size].astype(np.int64)

        n = self.trans_n_comps
        comps = rng.choice(self.c, size=n, replace=False).tolist()
        if self.shared_tokenization:
            # All compartments use comp 0's tokenization in translation data
            caches = [self.variant_ds.expansion_caches[0]] * n
        else:
            caches = [self.variant_ds.expansion_caches[c] for c in comps]
        ns = self.trans_n_switches  # number of segments

        # Alternating identical: word-by-word, each word in both compartments
        if self.trans_alt_ident:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
            # Find how much base content fits when each word is doubled
            base_toks = orig_full.tolist()
            result = []
            budget = self.seq_len
            for t in base_toks:
                tok_bytes = enc.decode_single_token_bytes(t)
                is_boundary = tok_bytes[:1] == b' '
                # Each word goes through both compartments
                exp_a = expand_sequence([t], caches[0])
                exp_b = expand_sequence([t], caches[1])
                cost = len(exp_a) + len(exp_b)
                if len(result) + cost > budget:
                    break
                result.extend(tok + comps[0] * ORIG_VOCAB for tok in exp_a)
                result.extend(tok + comps[1] * ORIG_VOCAB for tok in exp_b)

            full = result
            if len(full) >= self.seq_len + 1:
                full = full[:self.seq_len + 1]
            else:
                eos = 50256 + comps[-1] * ORIG_VOCAB
                full = full + [eos] * (self.seq_len + 1 - len(full))

            arr = np.array(full, dtype=np.int64)
            x = arr[:-1]
            y = arr[1:]
            w = np.ones(self.seq_len, dtype=np.float32)
            return x, y, w

        # Budget
        n_trans_toks = ns if self.use_trans_tokens else 0
        content_budget = self.seq_len - n_trans_toks

        if self.trans_mode == "identical":
            # Find how much base content fits when expanded ns times
            # (alternating between comps[0] and comps[1])
            n_base = self.base_start
            # Each segment is the same content in alternating compartments
            exp_per_seg = []
            for s in range(ns):
                ci = s % n
                exp_per_seg.append(len(expand_sequence(
                    orig_full[:n_base].tolist(), caches[ci])))

            while n_base < len(orig_full) - 1:
                tok = int(orig_full[n_base])
                adds = [len(caches[s % n].get(tok, [tok])) for s in range(ns)]
                if sum(exp_per_seg) + sum(adds) > content_budget:
                    break
                for s in range(ns):
                    exp_per_seg[s] += adds[s]
                n_base += 1

            base_content = orig_full[:n_base].tolist()
            segments = []
            for s in range(ns):
                ci = s % n
                exp = expand_sequence(base_content, caches[ci])
                segments.append([t + comps[ci] * ORIG_VOCAB for t in exp])

        else:  # continuation
            # Split content into ns parts, alternating compartments
            n_base = self.base_start * ns
            if n_base > len(orig_full) - 1:
                n_base = len(orig_full) - 1
            while n_base > 10:
                part_size = n_base // ns
                total_exp = 0
                for s in range(ns):
                    ci = s % n
                    ps = s * part_size
                    pe = ps + part_size if s < ns - 1 else n_base
                    total_exp += len(expand_sequence(
                        orig_full[ps:pe].tolist(), caches[ci]))
                if total_exp <= content_budget:
                    break
                n_base -= 10

            part_size = n_base // ns
            segments = []
            for s in range(ns):
                ci = s % n
                ps = s * part_size
                pe = ps + part_size if s < ns - 1 else n_base
                part = orig_full[ps:pe].tolist()
                exp = expand_sequence(part, caches[ci])
                segments.append([t + comps[ci] * ORIG_VOCAB for t in exp])

        # Assemble with optional TRANS tokens
        full = []
        for s in range(ns):
            ci = s % n
            if self.use_trans_tokens:
                full.append(self.trans_tokens[comps[ci]])
            full.extend(segments[s])

        if len(full) >= self.seq_len + 1:
            full = full[:self.seq_len + 1]
        else:
            last_comp = comps[(ns - 1) % n]
            eos = 50256 + last_comp * ORIG_VOCAB
            full = full + [eos] * (self.seq_len + 1 - len(full))

        arr = np.array(full, dtype=np.int64)
        x = arr[:-1]
        y = arr[1:]

        # Weight mask
        w = np.ones(self.seq_len, dtype=np.float32)
        pos = len(segments[0]) + (1 if self.use_trans_tokens else 0)
        if self.use_trans_tokens:
            w[0] = 0.0
        if pos < self.seq_len:
            w[pos:] = -1.0

        return x, y, w


def collate_translation(batch):
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    y = torch.from_numpy(np.stack([b[1] for b in batch]))
    w = torch.from_numpy(np.stack([b[2] for b in batch]))
    return x, y, w


if __name__ == "__main__":
    import time

    train_bin, _ = prepare_variant_tokenized(8, 512)
    var_ds = VariantTokenizerDataset(train_bin, 8, 512, target_expansion=1.5)

    orig_bin = os.path.join(DATA_DIR, "train_512.bin")
    ds = VariantTranslationMixDataset(var_ds, orig_bin, trans_ratio=0.5)

    print(f"Dataset: {len(ds):,} sequences, vocab={ds.vocab_size}")
    print(f"Base start estimate: {ds.base_start} tokens")

    # Sample some translation pairs
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    n_trans = 0
    n_normal = 0
    trans_lens = []
    for i in range(200):
        x, y, w = ds[i]
        if x[0] == ds.trans_token:
            n_trans += 1
            # Find second TRANS
            trans_positions = [j for j in range(len(x)) if x[j] == ds.trans_token]
            if len(trans_positions) >= 2:
                half1_len = trans_positions[1] - trans_positions[0] - 1
                half2_len = len(x) - trans_positions[1] - 1
                # Count non-pad in half2
                half2_nonpad = sum(1 for t in x[trans_positions[1]+1:] if t != 0)
                trans_lens.append((half1_len, half2_nonpad))
        else:
            n_normal += 1

    print(f"\nSample of 200: {n_trans} translation, {n_normal} normal")
    if trans_lens:
        h1 = [t[0] for t in trans_lens]
        h2 = [t[1] for t in trans_lens]
        print(f"Translation half lengths: half1={np.mean(h1):.0f}±{np.std(h1):.0f}, "
              f"half2={np.mean(h2):.0f}±{np.std(h2):.0f}")
        print(f"Total content: {np.mean([a+b for a,b in trans_lens]):.0f}±"
              f"{np.std([a+b for a,b in trans_lens]):.0f} (budget={ds.seq_len - 2})")

    # Show an example
    for i in range(200):
        x, y, w = ds[i]
        if x[0] == ds.trans_token:
            trans_pos = [j for j in range(len(x)) if x[j] == ds.trans_token]
            if len(trans_pos) >= 2:
                half1 = x[trans_pos[0]+1:trans_pos[1]]
                half2 = x[trans_pos[1]+1:]
                # Decode via mod
                text1 = enc.decode([int(t) % ORIG_VOCAB for t in half1 if t != 0])
                text2 = enc.decode([int(t) % ORIG_VOCAB for t in half2 if t != 0])
                comp1 = half1[0] // ORIG_VOCAB if len(half1) > 0 else -1
                comp2 = half2[0] // ORIG_VOCAB if len(half2) > 0 else -1
                print(f"\n=== Example translation pair ===")
                print(f"Comp {comp1} ({len(half1)} toks): {text1[:150]}...")
                print(f"Comp {comp2} ({len([t for t in half2 if t != 0])} toks): {text2[:150]}...")
                break

    # Speed test
    print(f"\nSpeed test (500 accesses):")
    t0 = time.time()
    for i in range(500):
        ds[np.random.randint(0, len(ds))]
    dt = time.time() - t0
    print(f"  {500/dt:.0f} seq/sec ({dt:.2f}s)")
