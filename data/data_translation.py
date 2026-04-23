"""Compartmentalized dataset with translation pair mixing."""

import os
import numpy as np
import torch
from data.data import DATA_DIR


ORIG_VOCAB = 50257


class TranslationMixDataset:
    """Dataset that mixes compartmentalized sequences with translation pairs.

    Normal sequences: standard compartmentalized data (offset token IDs).
    Translation pairs: [TRANS] [story in comp_i] [TRANS] [same story in comp_j]
    """

    def __init__(self, compartment_bin: str, original_bin: str, c: int,
                 seq_len: int = 512, trans_ratio: float = 0.1):
        self.seq_len = seq_len
        self.c = c
        self.trans_ratio = trans_ratio
        # Per-compartment TRANS tokens: TRANS_i = c * ORIG_VOCAB + i
        self.trans_tokens = [c * ORIG_VOCAB + i for i in range(c)]
        self.trans_token = c * ORIG_VOCAB  # legacy (first TRANS token)

        # Compartmentalized data (uint32)
        chunk_size = seq_len + 1
        self.comp_data = np.memmap(compartment_bin, dtype=np.uint32, mode="r")
        self.n_comp_seqs = len(self.comp_data) // chunk_size

        # Original data (uint16) for creating translation pairs
        self.orig_data = np.memmap(original_bin, dtype=np.uint16, mode="r")
        self.n_orig_seqs = len(self.orig_data) // chunk_size

        # Total dataset: same size as compartmentalized, but some replaced with translations
        self.n_sequences = self.n_comp_seqs

        self.rng = np.random.default_rng(42)

    def __len__(self):
        return self.n_sequences

    @property
    def vocab_size(self):
        return self.c * ORIG_VOCAB + self.c  # +c for per-compartment TRANS tokens

    def __getitem__(self, idx):
        chunk_size = self.seq_len + 1

        # Decide: translation pair or normal sequence
        # Use idx-based deterministic randomness so it's reproducible
        rng = np.random.default_rng(idx * 31337)

        if rng.random() < self.trans_ratio:
            return self._make_translation(rng)
        else:
            return self._make_normal(idx)

    def _make_normal(self, idx):
        """Return a normal compartmentalized sequence with weight=1 everywhere."""
        chunk_size = self.seq_len + 1
        start = idx * chunk_size
        chunk = self.comp_data[start:start + chunk_size].astype(np.int64)
        x = chunk[:-1]
        y = chunk[1:]
        w = np.ones(self.seq_len, dtype=np.float32)
        return x, y, w

    def _make_translation(self, rng):
        """Create a translation pair: [TRANS] [comp_i tokens] [TRANS] [comp_j tokens]."""
        # Pick a random original sequence
        orig_idx = rng.integers(0, self.n_orig_seqs)
        chunk_size = self.seq_len + 1
        start = orig_idx * chunk_size
        orig_chunk = self.orig_data[start:start + chunk_size].astype(np.int64)

        # Pick two different compartments
        ci, cj = rng.choice(self.c, size=2, replace=False)

        # Each half gets (seq_len - 2) // 2 tokens of content
        half_len = (self.seq_len - 2) // 2  # 255 for seq_len=512
        content = orig_chunk[:half_len]

        # Build sequence: [TRANS_ci] [content+ci*V] [TRANS_cj] [content+cj*V]
        trans_ci = np.array([self.trans_tokens[ci]], dtype=np.int64)
        trans_cj = np.array([self.trans_tokens[cj]], dtype=np.int64)
        src = content + ci * ORIG_VOCAB
        dst = content + cj * ORIG_VOCAB

        # [TRANS_ci] [src (half_len)] [TRANS_cj] [dst (half_len)] + 1 extra
        full = np.concatenate([trans_ci, src, trans_cj, dst, orig_chunk[half_len:half_len+1] + cj * ORIG_VOCAB])
        # full has length 513 = seq_len + 1
        x = full[:self.seq_len]
        y = full[1:self.seq_len + 1]

        # Weight mask: 1.0 for first half, weight_multiplier for second half
        # The caller applies the multiplier; we just mark which is which
        # w=0 for first TRANS prediction, w=1 for src half, w=2 for dst half (marker)
        w = np.ones(self.seq_len, dtype=np.float32)
        second_half_start = 1 + half_len + 1  # after [TRANS][src...][TRANS]
        w[second_half_start:] = -1.0  # sentinel: negative means "second half, apply multiplier"
        w[0] = 0.0  # don't weight the first TRANS prediction

        return x, y, w


def collate_translation(batch):
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    y = torch.from_numpy(np.stack([b[1] for b in batch]))
    w = torch.from_numpy(np.stack([b[2] for b in batch]))
    return x, y, w
