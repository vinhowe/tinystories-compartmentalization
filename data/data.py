"""Download TinyStories and pre-tokenize to memory-mapped binary files."""

import os
import struct
import json
import urllib.request
import numpy as np
import tiktoken

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRAIN_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
VALID_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"


def download_file(url: str, path: str):
    if os.path.exists(path):
        print(f"  {path} already exists, skipping download")
        return
    print(f"  Downloading {url} ...")
    urllib.request.urlretrieve(url, path)
    print(f"  Saved to {path}")


def tokenize_file(txt_path: str, bin_path: str, enc: tiktoken.Encoding, seq_len: int):
    """Tokenize text file into packed sequences stored as uint16 mmap file.

    Format: flat array of uint16 tokens, packed into (seq_len+1) chunks.
    Each chunk is (input, target) where target = input shifted by 1.
    """
    if os.path.exists(bin_path):
        size = os.path.getsize(bin_path)
        n_tokens = size // 2
        print(f"  {bin_path} already exists ({n_tokens:,} tokens), skipping")
        return

    print(f"  Tokenizing {txt_path} ...")
    eot = enc.eot_token

    all_tokens = []
    with open(txt_path, "r", encoding="utf-8") as f:
        story = []
        for line in f:
            line = line.strip()
            if line == "<|endoftext|>":
                if story:
                    text = "\n".join(story)
                    tokens = enc.encode_ordinary(text)
                    all_tokens.extend(tokens)
                    all_tokens.append(eot)
                    story = []
            else:
                if line:
                    story.append(line)
        # Handle last story
        if story:
            text = "\n".join(story)
            tokens = enc.encode_ordinary(text)
            all_tokens.extend(tokens)
            all_tokens.append(eot)

    # Pack into (seq_len+1) aligned chunks — drop the remainder
    chunk_size = seq_len + 1
    n_chunks = len(all_tokens) // chunk_size
    total = n_chunks * chunk_size
    arr = np.array(all_tokens[:total], dtype=np.uint16)
    arr.tofile(bin_path)
    print(f"  Wrote {bin_path}: {n_chunks:,} sequences, {total:,} tokens")


def prepare_data(seq_len: int = 512):
    os.makedirs(DATA_DIR, exist_ok=True)

    train_txt = os.path.join(DATA_DIR, "TinyStories-train.txt")
    valid_txt = os.path.join(DATA_DIR, "TinyStories-valid.txt")
    train_bin = os.path.join(DATA_DIR, f"train_{seq_len}.bin")
    valid_bin = os.path.join(DATA_DIR, f"valid_{seq_len}.bin")

    print("Downloading TinyStories...")
    download_file(TRAIN_URL, train_txt)
    download_file(VALID_URL, valid_txt)

    enc = tiktoken.get_encoding("gpt2")

    print("Tokenizing...")
    tokenize_file(train_txt, train_bin, enc, seq_len)
    tokenize_file(valid_txt, valid_bin, enc, seq_len)

    return train_bin, valid_bin


class MemmapDataset:
    """Memory-mapped dataset of pre-tokenized sequences."""

    def __init__(self, bin_path: str, seq_len: int = 512):
        self.seq_len = seq_len
        chunk_size = seq_len + 1
        file_size = os.path.getsize(bin_path)
        self.n_tokens = file_size // 2  # uint16
        self.n_sequences = self.n_tokens // chunk_size
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        chunk_size = self.seq_len + 1
        start = idx * chunk_size
        chunk = self.data[start : start + chunk_size].astype(np.int64)
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


if __name__ == "__main__":
    prepare_data()
