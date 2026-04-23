"""Sweep prompts × compartment assignments to understand routing behavior.

For each prompt:
  - Mode 1: generate in comp 0, 3, 7
  - Mode 2: mixed comp {0,1} with 3 different assignment patterns
  - Mode 3: mixed all 8 with 3 random seeds

For each generation, print:
  Line 1: decoded text (mod out compartment offset)
  Line 2: compartment IDs of generated tokens
"""

import argparse
import numpy as np
import torch
import tiktoken

from model import LLaMANano, ModelConfig

ORIG_VOCAB = 50257


def generate(model, idx, max_new_tokens, temperature=0.8, top_k=50):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.max_seq_len:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        if temperature > 0:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = logits.argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, idx_next], dim=1)
        tok_mod = idx_next.item() % ORIG_VOCAB
        if tok_mod == 50256:
            break
    return idx


def run_and_print(model, tokens, enc, label, max_tokens, temperature, top_k, f):
    prompt_comps = [t // ORIG_VOCAB for t in tokens]
    prompt_text = enc.decode([t % ORIG_VOCAB for t in tokens])
    device = next(model.parameters()).device

    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        out = generate(model, idx, max_tokens, temperature, top_k)

    all_toks = out[0].tolist()
    gen_toks = all_toks[len(tokens):]
    gen_text = enc.decode([t % ORIG_VOCAB for t in gen_toks])
    gen_comps = [t // ORIG_VOCAB for t in gen_toks]
    comp_counts = {}
    for c in gen_comps:
        comp_counts[c] = comp_counts.get(c, 0) + 1

    line = f"[{label}] prompt_comps={prompt_comps}"
    print(line); f.write(line + "\n")
    line = f"  prompt: {prompt_text!r}"
    print(line); f.write(line + "\n")
    line = f"  output: {gen_text}"
    print(line); f.write(line + "\n")
    line = f"  comps:  {''.join(str(c) for c in gen_comps)}"
    print(line); f.write(line + "\n")
    line = f"  counts: {comp_counts}"
    print(line); f.write(line + "\n")
    f.write("\n")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=str)
    p.add_argument("--max_tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out_file", type=str, default=None)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = ModelConfig(**ckpt["config"])
    model = LLaMANano(config).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    c = config.vocab_size // ORIG_VOCAB

    enc = tiktoken.get_encoding("gpt2")

    if args.out_file is None:
        step = ckpt.get("step", "?")
        args.out_file = f"generation_sweep_step{step}.txt"

    prompts = [
        "Once upon a time",
        "The little dog",
        "Lily was very happy because",
        "One day, a boy named Tom went to",
        "There was a big red",
    ]

    with open(args.out_file, "w") as f:
        header = f"Checkpoint: {args.checkpoint} (step {ckpt.get('step', '?')})"
        print(header); f.write(header + "\n")
        f.write(f"temperature={args.temperature}, top_k={args.top_k}, max_tokens={args.max_tokens}\n")
        f.write("=" * 70 + "\n\n")

        for prompt in prompts:
            base_tokens = enc.encode(prompt)

            section = f"PROMPT: {prompt!r} ({len(base_tokens)} tokens)"
            print("\n" + section); f.write(section + "\n")
            f.write("-" * 50 + "\n")

            # Mode 1: single compartment
            for comp in [0, 3, 7]:
                tokens = [t + comp * ORIG_VOCAB for t in base_tokens]
                run_and_print(model, tokens, enc, f"single c={comp}", args.max_tokens,
                              args.temperature, args.top_k, f)

            # Mode 2: two compartments, different patterns
            patterns_2c = [
                ("alt_01", [0, 1]),           # alternating
                ("alt_10", [1, 0]),           # alternating reversed
                ("first_half_0", None),        # first half comp 0, second half comp 1
            ]
            for pat_name, pat in patterns_2c:
                if pat is not None:
                    tokens = [t + pat[i % len(pat)] * ORIG_VOCAB
                              for i, t in enumerate(base_tokens)]
                else:
                    mid = len(base_tokens) // 2
                    tokens = ([t + 0 * ORIG_VOCAB for t in base_tokens[:mid]] +
                              [t + 1 * ORIG_VOCAB for t in base_tokens[mid:]])
                run_and_print(model, tokens, enc, f"2comp {pat_name}", args.max_tokens,
                              args.temperature, args.top_k, f)

            # Mode 3: all compartments, different random seeds
            for seed in [0, 42, 99]:
                rng = np.random.default_rng(seed)
                comps = rng.integers(0, c, size=len(base_tokens)).tolist()
                tokens = [t + comp * ORIG_VOCAB for t, comp in zip(base_tokens, comps)]
                run_and_print(model, tokens, enc, f"all8 seed={seed}", args.max_tokens,
                              args.temperature, args.top_k, f)

            f.write("\n")

    print(f"\nSaved to {args.out_file}")


if __name__ == "__main__":
    main()
