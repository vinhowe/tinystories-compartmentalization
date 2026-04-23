"""Create BPE tokenizer variants by randomly dropping merges.

Start from GPT-2 tokenizer. For each variant, randomly drop some fraction
of merges. Measure: tokens per story, compression ratio, overlap in
tokenization between variants.
"""

import tiktoken
import numpy as np
import json
import regex
import time
from pathlib import Path


def get_gpt2_merges():
    """Extract GPT-2 BPE merge rules from tiktoken."""
    enc = tiktoken.get_encoding("gpt2")
    # tiktoken stores the mergeable ranks as bytes -> rank
    # We need to reconstruct the merge list from this
    # The merge order is implicit in the rank ordering
    mergeable = enc._mergeable_ranks

    # Sort by rank to get merge order
    sorted_tokens = sorted(mergeable.items(), key=lambda x: x[1])

    # First 256 entries are single bytes (not merges)
    # Everything after is a merge of two existing tokens
    byte_tokens = {bytes([i]): i for i in range(256)}

    merges = []
    vocab = dict(byte_tokens)

    for token_bytes, rank in sorted_tokens:
        if len(token_bytes) == 1:
            continue  # skip single bytes
        # Find the split point: try all possible splits
        # The correct split is the one where both halves are in vocab
        found = False
        for split in range(1, len(token_bytes)):
            left = token_bytes[:split]
            right = token_bytes[split:]
            if left in vocab and right in vocab:
                merges.append((left, right, token_bytes))
                vocab[token_bytes] = rank
                found = True
                break
        if not found:
            # Multi-step merge - add to vocab anyway
            vocab[token_bytes] = rank

    return merges, vocab


def make_variant_tokenizer(merges, drop_indices):
    """Create a tokenizer with specified merges dropped.

    Returns a function that tokenizes text into byte-level tokens,
    applying only the non-dropped merges in order.
    """
    kept_merges = [(i, m) for i, m in enumerate(merges) if i not in drop_indices]

    # Build merge lookup: (left_bytes, right_bytes) -> merged_bytes
    # Only include kept merges, in order
    merge_ranks = {}
    for rank, (_, (left, right, merged)) in enumerate(kept_merges):
        merge_ranks[(left, right)] = rank

    # GPT-2 pattern for pre-tokenization
    pat = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def tokenize(text):
        tokens = []
        for match in pat.finditer(text):
            word = match.group()
            # Start with bytes
            word_tokens = [bytes([b]) for b in word.encode('utf-8')]

            # Apply merges greedily in rank order
            while len(word_tokens) > 1:
                # Find the lowest-rank merge pair
                best_rank = float('inf')
                best_idx = -1
                for i in range(len(word_tokens) - 1):
                    pair = (word_tokens[i], word_tokens[i + 1])
                    if pair in merge_ranks and merge_ranks[pair] < best_rank:
                        best_rank = merge_ranks[pair]
                        best_idx = i
                if best_idx == -1:
                    break
                # Apply the merge
                left = word_tokens[best_idx]
                right = word_tokens[best_idx + 1]
                merged = left + right
                word_tokens = word_tokens[:best_idx] + [merged] + word_tokens[best_idx + 2:]

            tokens.extend(word_tokens)
        return tokens

    return tokenize


def tokenize_gpt2(text):
    """Reference GPT-2 tokenization via tiktoken."""
    enc = tiktoken.get_encoding("gpt2")
    return enc.encode(text)


def load_stories(n=1000):
    """Load n TinyStories for analysis."""
    data_dir = Path("data")
    # Try to load from the raw text if available
    raw_file = data_dir / "TinyStoriesV2-GPT4-train.txt"
    if raw_file.exists():
        stories = []
        current = []
        with open(raw_file) as f:
            for line in f:
                if line.strip() == "<|endoftext|>":
                    if current:
                        stories.append("\n".join(current))
                        current = []
                        if len(stories) >= n:
                            break
                else:
                    current.append(line.rstrip())
        return stories

    # Fallback: decode from tokenized binary
    enc = tiktoken.get_encoding("gpt2")
    bin_file = data_dir / "train_512.bin"
    if bin_file.exists():
        data = np.memmap(str(bin_file), dtype=np.uint16, mode="r")
        chunk_size = 513
        stories = []
        for i in range(min(n, len(data) // chunk_size)):
            toks = data[i * chunk_size:(i + 1) * chunk_size].tolist()
            # Find EOS
            try:
                eos = toks.index(50256)
                toks = toks[:eos]
            except ValueError:
                pass
            stories.append(enc.decode(toks))
        return stories

    raise FileNotFoundError("No TinyStories data found")


def main():
    print("Extracting GPT-2 merges...")
    t0 = time.time()
    merges, vocab = get_gpt2_merges()
    n_merges = len(merges)
    print(f"  {n_merges} merges extracted in {time.time()-t0:.1f}s")

    print("\nLoading stories...")
    stories = load_stories(500)
    print(f"  {len(stories)} stories loaded")

    # Reference: GPT-2 tokenization
    enc = tiktoken.get_encoding("gpt2")
    ref_lengths = [len(enc.encode(s)) for s in stories]
    ref_mean = np.mean(ref_lengths)
    print(f"\nGPT-2 reference: mean {ref_mean:.1f} tokens/story")

    # Test different drop rates
    drop_rates = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    n_variants_per_rate = 3

    print(f"\n{'drop%':>6s} {'var':>4s} {'mean_toks':>10s} {'ratio':>7s} {'std_toks':>9s} "
          f"{'example_word':>15s}")
    print("-" * 60)

    # Pick some example words to show tokenization differences
    example_words = ["playing", "because", "beautiful", "important", "together",
                     "suddenly", "everyone", "something", "yesterday", "adventure"]

    for drop_rate in drop_rates:
        n_drop = int(n_merges * drop_rate)

        for v in range(n_variants_per_rate):
            rng = np.random.default_rng(42 + v * 1000)
            drop_idx = set(rng.choice(n_merges, size=n_drop, replace=False).tolist()) if n_drop > 0 else set()

            tokenize = make_variant_tokenizer(merges, drop_idx)

            # Tokenize stories
            lengths = []
            for s in stories[:100]:  # subset for speed
                toks = tokenize(s)
                lengths.append(len(toks))
            mean_len = np.mean(lengths)
            std_len = np.std(lengths)
            ratio = mean_len / np.mean([len(enc.encode(s)) for s in stories[:100]])

            # Show how an example word tokenizes
            word = example_words[v % len(example_words)]
            word_toks = tokenize(word)
            word_repr = "|".join(t.decode('utf-8', errors='replace') for t in word_toks)

            print(f"{drop_rate:>6.0%} {v:>4d} {mean_len:>10.1f} {ratio:>7.2f}x {std_len:>9.1f} "
                  f"{word:>12s} → {word_repr}")

    # Detailed comparison: 3 variants at 15% drop rate
    print(f"\n\n=== Detailed: 3 variants at 15% drop rate ===")
    variants = []
    for v in range(3):
        rng = np.random.default_rng(42 + v * 1000)
        n_drop = int(n_merges * 0.15)
        drop_idx = set(rng.choice(n_merges, size=n_drop, replace=False).tolist())
        tokenize = make_variant_tokenizer(merges, drop_idx)
        variants.append(tokenize)

    print(f"\nWord tokenization comparison:")
    print(f"{'word':>15s} {'GPT-2':>15s} {'var0':>15s} {'var1':>15s} {'var2':>15s}")
    print("-" * 65)
    for word in example_words:
        gpt2_toks = enc.encode(word)
        gpt2_repr = "|".join(enc.decode([t]) for t in gpt2_toks)
        var_reprs = []
        for tokenize in variants:
            toks = tokenize(word)
            var_reprs.append("|".join(t.decode('utf-8', errors='replace') for t in toks))
        print(f"{word:>15s} {gpt2_repr:>15s} {var_reprs[0]:>15s} {var_reprs[1]:>15s} {var_reprs[2]:>15s}")

    # Pairwise agreement: for each story, what fraction of token boundaries agree?
    print(f"\nPairwise token length correlation (100 stories):")
    all_lengths = []
    for v, tokenize in enumerate(variants):
        lens = [len(tokenize(s)) for s in stories[:100]]
        all_lengths.append(lens)
    ref_lens = [len(enc.encode(s)) for s in stories[:100]]
    all_lengths.insert(0, ref_lens)
    names = ["GPT-2", "var0", "var1", "var2"]

    print(f"{'':>8s}", end="")
    for n in names:
        print(f" {n:>8s}", end="")
    print()
    for i, ni in enumerate(names):
        print(f"{ni:>8s}", end="")
        for j, nj in enumerate(names):
            corr = np.corrcoef(all_lengths[i], all_lengths[j])[0, 1]
            print(f" {corr:>8.3f}", end="")
        print()

    print(f"\nMean tokens/story:")
    for i, n in enumerate(names):
        print(f"  {n}: {np.mean(all_lengths[i]):.1f} (std {np.std(all_lengths[i]):.1f})")


if __name__ == "__main__":
    main()
