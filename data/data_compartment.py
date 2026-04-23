"""Split TinyStories into c compartments with disjoint tokenizer vocab subsets."""

import os
import numpy as np

from data.data import DATA_DIR, MemmapDataset


def prepare_compartmentalized(c: int, seq_len: int = 512):
    """Take pre-tokenized data and create c compartments with disjoint vocab.

    Split sequences into c groups. Group i has all token IDs offset by i * 50257.
    Total vocab size = c * 50257.
    """
    src_train = os.path.join(DATA_DIR, f"train_{seq_len}.bin")
    src_valid = os.path.join(DATA_DIR, f"valid_{seq_len}.bin")
    out_train = os.path.join(DATA_DIR, f"train_{seq_len}_c{c}.bin")
    out_valid = os.path.join(DATA_DIR, f"valid_{seq_len}_c{c}.bin")

    orig_vocab = 50257

    for src, out, name in [(src_train, out_train, "train"), (src_valid, out_valid, "valid")]:
        if os.path.exists(out):
            size = os.path.getsize(out)
            print(f"  {out} already exists ({size // 2:,} tokens), skipping")
            continue

        print(f"  Creating {name} compartmentalized data (c={c})...")
        data = np.memmap(src, dtype=np.uint16, mode="r")
        chunk_size = seq_len + 1
        n_sequences = len(data) // chunk_size

        # Split sequences into c groups, offset each group's token IDs
        # Use uint32 since max token ID = (c-1)*50257 + 50256 which exceeds uint16 for c>1
        result = np.empty(n_sequences * chunk_size, dtype=np.uint32)

        seqs_per_group = n_sequences // c
        for i in range(c):
            start_seq = i * seqs_per_group
            end_seq = (i + 1) * seqs_per_group if i < c - 1 else n_sequences
            start_tok = start_seq * chunk_size
            end_tok = end_seq * chunk_size
            chunk = data[start_tok:end_tok].astype(np.uint32)
            chunk += i * orig_vocab
            result[start_tok:end_tok] = chunk

        # Shuffle at sequence level
        result = result.reshape(-1, chunk_size)
        rng = np.random.default_rng(42)
        rng.shuffle(result)
        result = result.reshape(-1)

        result.tofile(out)
        print(f"  Wrote {out}: {n_sequences:,} sequences, vocab_size={c * orig_vocab}")

    return out_train, out_valid


class MemmapDataset32(MemmapDataset):
    """Memory-mapped dataset with uint32 tokens for large vocabs."""

    def __init__(self, bin_path: str, seq_len: int = 512):
        self.seq_len = seq_len
        chunk_size = seq_len + 1
        file_size = os.path.getsize(bin_path)
        self.n_tokens = file_size // 4  # uint32
        self.n_sequences = self.n_tokens // chunk_size
        self.data = np.memmap(bin_path, dtype=np.uint32, mode="r")

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        chunk_size = self.seq_len + 1
        start = idx * chunk_size
        chunk = self.data[start : start + chunk_size].astype(np.int64)
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


if __name__ == "__main__":
    import sys
    c = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    prepare_compartmentalized(c)
