"""Compartmentalized dataset with per-compartment tokenizer variants.

Instead of just offsetting token IDs, each compartment uses a different
tokenizer variant (BPE with randomly dropped merges). The transform is
applied on-the-fly by streaming through the base-tokenized data and
undoing dropped merges.

This is the prototype for the large-scale approach needed at FineWeb scale,
where pre-tokenizing 8 variants is too expensive in storage.
"""

import os
import time
import numpy as np
import tiktoken

from data.data import DATA_DIR, prepare_data


def get_gpt2_merge_table():
    """Build merge table: token_id -> (left_id, right_id) for all BPE merges.

    Returns:
        merge_table: dict mapping merged token ID to (left_id, right_id)
        merge_list: list of (left_id, right_id, merged_id) in merge order
    """
    enc = tiktoken.get_encoding("gpt2")
    mergeable = enc._mergeable_ranks

    # Sort by rank
    sorted_tokens = sorted(mergeable.items(), key=lambda x: x[1])

    # Build bytes->id vocab starting with single bytes
    bytes_to_id = {}
    for token_bytes, rank in sorted_tokens:
        bytes_to_id[token_bytes] = rank

    # For each multi-byte token, find its merge split
    merge_table = {}  # merged_id -> (left_id, right_id)
    merge_list = []   # ordered list of (left_id, right_id, merged_id)

    for token_bytes, rank in sorted_tokens:
        if len(token_bytes) == 1:
            continue
        # Find the correct split: both halves must be in vocab with lower rank
        for split in range(1, len(token_bytes)):
            left_bytes = token_bytes[:split]
            right_bytes = token_bytes[split:]
            if left_bytes in bytes_to_id and right_bytes in bytes_to_id:
                left_id = bytes_to_id[left_bytes]
                right_id = bytes_to_id[right_bytes]
                if left_id < rank and right_id < rank:
                    merge_table[rank] = (left_id, right_id)
                    merge_list.append((left_id, right_id, rank))
                    break

    return merge_table, merge_list


def make_dropped_merge_set(merge_list, drop_rate, seed):
    """Select which merges to drop for a compartment variant (uniform random).

    Returns set of merged token IDs whose merges are dropped.
    DEPRECATED: use make_budget_dropped_merge_set for balanced expansion.
    """
    rng = np.random.default_rng(seed)
    n_merges = len(merge_list)
    n_drop = int(n_merges * drop_rate)
    drop_indices = rng.choice(n_merges, size=n_drop, replace=False)
    return {merge_list[i][2] for i in drop_indices}


def compute_merge_frequencies(base_bin, merge_table, n_sample=50000):
    """Count how many times each merged token appears in the corpus.

    Returns dict: token_id -> frequency count.
    """
    data = np.memmap(base_bin, dtype=np.uint16, mode="r")
    n_tokens = min(len(data), n_sample * 513)
    chunk = data[:n_tokens]

    freq = {}
    unique, counts = np.unique(chunk, return_counts=True)
    for tok, cnt in zip(unique, counts):
        tok = int(tok)
        if tok in merge_table:
            freq[tok] = int(cnt)
    return freq


def build_cascade_children(merge_table):
    """For each merge, find which higher merges depend on it.

    Returns dict: token_id -> set of token_ids that use it as left or right child.
    """
    children = {}  # parent_id -> set of dependent merged_ids
    for merged_id, (left, right) in merge_table.items():
        children.setdefault(left, set()).add(merged_id)
        children.setdefault(right, set()).add(merged_id)
    return children


def compute_cascade_cost(token_id, merge_table, children, freq, cache=None):
    """Total expansion cost of dropping this merge: its own frequency plus
    all transitive dependents' frequencies.
    """
    if cache is not None and token_id in cache:
        return cache[token_id]

    cost = freq.get(token_id, 0)
    if token_id in children:
        for dep in children[token_id]:
            if dep in merge_table:
                cost += compute_cascade_cost(dep, merge_table, children, freq, cache)

    if cache is not None:
        cache[token_id] = cost
    return cost


def measure_expansion(base_sample, expansion_cache):
    """Measure actual expansion ratio on a sample of base tokens."""
    total_base = len(base_sample)
    total_expanded = sum(
        len(expansion_cache[t]) if t in expansion_cache else 1
        for t in base_sample
    )
    return total_expanded / total_base


def make_budget_dropped_merge_set(merge_list, merge_table, base_bin,
                                   target_expansion, seed,
                                   freq=None, children=None, cost_cache=None):
    """Select merges to drop to hit a target expansion ratio.

    Shuffles merges randomly, adds drops one by one, tracks expansion
    incrementally via token frequencies, stops when target is reached.

    Args:
        target_expansion: desired ratio, e.g. 1.15 means 15% more tokens
        seed: random seed for this compartment

    Returns: set of merged token IDs to drop, actual expansion ratio
    """
    if freq is None:
        freq = compute_merge_frequencies(base_bin, merge_table)
    if children is None:
        children = build_cascade_children(merge_table)

    # Total tokens in frequency sample (for computing ratio)
    data = np.memmap(base_bin, dtype=np.uint16, mode="r")
    n_sample = min(len(data), 50000 * 513)
    total_base_tokens = n_sample

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(merge_list)).tolist()

    dropped = set()
    expansion_cache = {}  # token_id -> [expanded tokens]
    # Running count: total extra tokens added by all drops so far
    extra_tokens = 0

    for idx in indices:
        left, right, merged = merge_list[idx]
        f = freq.get(merged, 0)

        # Before dropping: this token contributes 1 token per occurrence = f tokens
        # After dropping: it expands to len(expanded) tokens per occurrence
        # But we need to compute expanded AFTER adding to dropped set
        dropped.add(merged)
        expanded = undo_merges_token(merged, dropped, merge_table)
        expansion_cache[merged] = expanded

        # Update any already-dropped tokens that depend on this merge
        # Their expansion might have grown
        old_extras_from_deps = 0
        new_extras_from_deps = 0
        if merged in children:
            for dep in children[merged]:
                if dep in dropped and dep != merged:
                    dep_freq = freq.get(dep, 0)
                    old_len = len(expansion_cache.get(dep, [dep]))
                    old_extras_from_deps += dep_freq * (old_len - 1)
                    new_expanded = undo_merges_token(dep, dropped, merge_table)
                    expansion_cache[dep] = new_expanded
                    new_extras_from_deps += dep_freq * (len(new_expanded) - 1)

        # Net change: this merge's direct contribution + cascade updates
        direct_extra = f * (len(expanded) - 1)
        cascade_delta = new_extras_from_deps - old_extras_from_deps
        step_cost = direct_extra + cascade_delta

        # If this single merge would overshoot by more than 2%, skip it
        target_extra = (target_expansion - 1.0) * total_base_tokens
        if extra_tokens + step_cost > target_extra * 1.02 and step_cost > target_extra * 0.01:
            # Undo: remove from dropped, revert cache
            dropped.discard(merged)
            if merged in expansion_cache:
                del expansion_cache[merged]
            # Revert dependent cache entries
            if merged in children:
                for dep in children[merged]:
                    if dep in dropped:
                        expansion_cache[dep] = undo_merges_token(dep, dropped, merge_table)
            continue

        extra_tokens += step_cost

        ratio = 1.0 + extra_tokens / total_base_tokens
        if ratio >= target_expansion:
            break

    actual_ratio = 1.0 + extra_tokens / total_base_tokens
    return dropped, actual_ratio


def undo_merges_token(token_id, dropped_set, merge_table):
    """Recursively split a token if its merge was dropped.

    Returns list of token IDs after undoing all dropped merges.
    """
    if token_id < 256:
        return [token_id]
    if token_id not in dropped_set:
        return [token_id]
    left, right = merge_table[token_id]
    return undo_merges_token(left, dropped_set, merge_table) + \
           undo_merges_token(right, dropped_set, merge_table)


def build_expansion_cache(dropped_set, merge_table):
    """Pre-compute the expansion for every token that needs splitting.

    Returns dict: token_id -> list of expanded token IDs.
    Only contains entries for tokens that actually expand (are in dropped_set
    or have descendants in dropped_set).
    """
    cache = {}
    for token_id in dropped_set:
        expanded = undo_merges_token(token_id, dropped_set, merge_table)
        cache[token_id] = expanded
    return cache


def expand_sequence(seq, expansion_cache):
    """Expand a token sequence by undoing dropped merges.

    Uses pre-computed cache for speed. Tokens not in cache pass through unchanged.
    """
    result = []
    for t in seq:
        if t in expansion_cache:
            result.extend(expansion_cache[t])
        else:
            result.append(t)
    return result


class VariantTokenizerDataset:
    """Dataset that reads base-tokenized data and applies per-compartment
    merge-undo transforms on the fly.

    Each __getitem__ returns a sequence from a random compartment, with
    token IDs offset by compartment and truncated/padded to seq_len.
    """

    def __init__(self, base_bin, n_compartments, seq_len, drop_rate=0.15,
                 target_expansion=None, expansion_range=None, base_seed=42):
        """
        Args:
            drop_rate: used if target_expansion and expansion_range are None (legacy)
            target_expansion: if set, all compartments use this ratio (e.g., 1.5)
            expansion_range: if set, tuple (lo, hi) — linearly space targets across
                             compartments. Overrides target_expansion.
        """
        self.seq_len = seq_len
        self.n_compartments = n_compartments

        # Load base data
        chunk_size = seq_len + 1
        self.base_data = np.memmap(base_bin, dtype=np.uint16, mode="r")
        self.n_base_tokens = len(self.base_data)
        self.n_base_sequences = self.n_base_tokens // chunk_size
        self.chunk_size = chunk_size

        # Build merge table (shared across compartments)
        self.merge_table, self.merge_list = get_gpt2_merge_table()

        # Determine per-compartment targets
        if expansion_range is not None:
            lo, hi = expansion_range
            per_comp_targets = [lo + (hi - lo) * c / max(n_compartments - 1, 1)
                                for c in range(n_compartments)]
        elif target_expansion is not None:
            per_comp_targets = [target_expansion] * n_compartments
        else:
            per_comp_targets = None

        # Build per-compartment expansion caches
        self.expansion_caches = []
        self.dropped_sets = []

        if per_comp_targets is not None:
            freq = compute_merge_frequencies(base_bin, self.merge_table)
            children = build_cascade_children(self.merge_table)
            for c in range(n_compartments):
                t = per_comp_targets[c]
                if t <= 1.01:
                    self.dropped_sets.append(set())
                    self.expansion_caches.append({})
                else:
                    dropped, est_exp = make_budget_dropped_merge_set(
                        self.merge_list, self.merge_table, base_bin,
                        t, seed=base_seed + c * 1000,
                        freq=freq, children=children)
                    cache = build_expansion_cache(dropped, self.merge_table)
                    self.dropped_sets.append(dropped)
                    self.expansion_caches.append(cache)
        else:
            for c in range(n_compartments):
                dropped = make_dropped_merge_set(
                    self.merge_list, drop_rate, seed=base_seed + c * 1000)
                cache = build_expansion_cache(dropped, self.merge_table)
                self.dropped_sets.append(dropped)
                self.expansion_caches.append(cache)

        # Total dataset size = base_sequences
        self.n_sequences = self.n_base_sequences

    def __len__(self):
        return self.n_sequences

    @property
    def vocab_size(self):
        """Total vocab = n_compartments * base_vocab. Each compartment's tokens
        are offset by c * ORIG_VOCAB."""
        return self.n_compartments * 50257

    def __getitem__(self, idx):
        """Return (x, y) for a randomly assigned compartment.

        The compartment is deterministic per idx for reproducibility.
        """
        # Deterministic compartment assignment based on idx
        # Assign base sequences round-robin across compartments
        comp = idx % self.n_compartments
        base_idx = idx // self.n_compartments

        if base_idx >= self.n_base_sequences:
            base_idx = base_idx % self.n_base_sequences

        # Read base chunk
        start = base_idx * self.chunk_size
        base_chunk = self.base_data[start:start + self.chunk_size].astype(np.int64)

        # Expand by undoing dropped merges
        expanded = expand_sequence(base_chunk.tolist(), self.expansion_caches[comp])

        # Offset token IDs for this compartment
        expanded = [t + comp * 50257 for t in expanded]

        # Truncate or pad to seq_len + 1
        if len(expanded) >= self.seq_len + 1:
            expanded = expanded[:self.seq_len + 1]
        else:
            # Pad with the compartment's EOS token
            eos = 50256 + comp * 50257
            expanded = expanded + [eos] * (self.seq_len + 1 - len(expanded))

        arr = np.array(expanded, dtype=np.int64)
        x = arr[:-1]
        y = arr[1:]
        return x, y

    def get_expansion_stats(self, n_sample=200):
        """Measure expansion statistics per compartment."""
        stats = {}
        for c in range(self.n_compartments):
            cache = self.expansion_caches[c]
            lengths = []
            for i in range(min(n_sample, self.n_base_sequences)):
                start = i * self.chunk_size
                base = self.base_data[start:start + self.chunk_size].astype(np.int64)
                expanded = expand_sequence(base.tolist(), cache)
                lengths.append(len(expanded))
            stats[c] = {
                "mean_len": float(np.mean(lengths)),
                "std_len": float(np.std(lengths)),
                "expansion_ratio": float(np.mean(lengths)) / self.chunk_size,
                "n_dropped_merges": len(self.dropped_sets[c]),
                "n_cached_expansions": len(cache),
            }
        return stats


def prepare_variant_tokenized(n_compartments, seq_len=512, drop_rate=0.15,
                               base_seed=42):
    """Prepare data (download/tokenize base if needed) and return dataset paths.

    Returns (train_base_bin, valid_base_bin) — the variant transform is
    applied on-the-fly by VariantTokenizerDataset.
    """
    train_bin, valid_bin = prepare_data(seq_len)
    return train_bin, valid_bin


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--c", type=int, default=8)
    p.add_argument("--drop_rate", type=float, default=0.15)
    p.add_argument("--target_expansion", type=float, default=None,
                   help="if set, use budget-based dropping (e.g., 1.15)")
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    train_bin, valid_bin = prepare_variant_tokenized(args.c, args.seq_len)

    mode = f"target={args.target_expansion}x" if args.target_expansion else f"drop={args.drop_rate}"
    print(f"Building variant tokenizer dataset (c={args.c}, {mode})...")
    t0 = time.time()
    ds = VariantTokenizerDataset(train_bin, args.c, args.seq_len,
                                  drop_rate=args.drop_rate,
                                  target_expansion=args.target_expansion,
                                  base_seed=args.seed)
    print(f"  Init time: {time.time()-t0:.1f}s")
    print(f"  Base sequences: {ds.n_base_sequences:,}")
    print(f"  Total sequences: {ds.n_sequences:,}")
    print(f"  Vocab size: {ds.vocab_size:,}")

    # Expansion stats
    print(f"\nExpansion stats (sample of 500 sequences):")
    stats = ds.get_expansion_stats(500)
    ratios = [stats[c]['expansion_ratio'] for c in range(args.c)]
    for c in range(args.c):
        s = stats[c]
        print(f"  Comp {c}: mean_len={s['mean_len']:.1f} "
              f"(ratio={s['expansion_ratio']:.3f}x) "
              f"dropped={s['n_dropped_merges']} cached={s['n_cached_expansions']}")
    print(f"  Range: {min(ratios):.3f}x - {max(ratios):.3f}x "
          f"(spread: {max(ratios)-min(ratios):.4f})")

    # Speed test
    print(f"\nSpeed test (1000 random accesses):")
    t0 = time.time()
    for i in range(1000):
        x, y = ds[np.random.randint(0, len(ds))]
    dt = time.time() - t0
    print(f"  {1000/dt:.0f} sequences/sec ({dt:.2f}s total)")

    # Show example tokenizations
    enc = tiktoken.get_encoding("gpt2")
    print(f"\nExample: base sequence 0, each compartment:")
    base_start = 0
    base_chunk = ds.base_data[base_start:base_start + ds.chunk_size].astype(np.int64)
    base_text = enc.decode(base_chunk[:50].tolist())
    print(f"  Text: {base_text[:100]!r}...")
    print(f"  Base tokens (first 20): {base_chunk[:20].tolist()}")
    for c in range(min(4, args.c)):
        expanded = expand_sequence(base_chunk[:50].tolist(), ds.expansion_caches[c])
        print(f"  Comp {c} expanded (first 30): {expanded[:30]} (len {len(expanded)} from 50)")

    # Show word-level differences
    example_words = ["playing", "because", "beautiful", "important", "together",
                     "suddenly", "everyone", "something"]
    print(f"\nWord tokenization comparison:")
    print(f"  {'word':>12s}  {'GPT-2':>10s}", end="")
    for c in range(min(4, args.c)):
        print(f"  {'comp'+str(c):>12s}", end="")
    print()
    for word in example_words:
        gpt2_toks = enc.encode(word)
        gpt2_repr = "|".join(enc.decode([t]) for t in gpt2_toks)
        print(f"  {word:>12s}  {gpt2_repr:>10s}", end="")
        base_toks = gpt2_toks
        for c in range(min(4, args.c)):
            expanded = expand_sequence(base_toks, ds.expansion_caches[c])
            rep = "|".join(enc.decode([t]) for t in expanded)
            print(f"  {rep:>12s}", end="")
        print()
