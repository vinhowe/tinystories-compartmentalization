"""Generate stories with cross-compartment prompting.

Three modes:
1. Single compartment: prompt in comp c, generate in comp c
2. Mixed 2-compartment: prompt tokens alternate between comp 0 and 1
3. Mixed all: each prompt token randomly assigned to one of c compartments

For mixed modes, generation uses top-k over ALL compartments, then
decodes by modding out the compartment offset.
"""

import argparse
import numpy as np
import torch
import tiktoken

from model import LLaMANano, ModelConfig

ORIG_VOCAB = 50257


def generate(model, idx, max_new_tokens, temperature=0.8, top_k=50,
             restrict_to_comp=None):
    """Generate tokens. If restrict_to_comp is set, mask logits to that compartment."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.max_seq_len:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(idx_cond)
        logits = logits[:, -1, :]  # (1, vocab_size)

        if restrict_to_comp is not None:
            # Mask out all other compartments
            mask = torch.ones_like(logits) * float("-inf")
            lo = restrict_to_comp * ORIG_VOCAB
            hi = lo + ORIG_VOCAB
            mask[:, lo:hi] = 0
            logits = logits + mask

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

        # Check for EOS in any compartment
        tok_mod = idx_next.item() % ORIG_VOCAB
        if tok_mod == 50256:  # <|endoftext|>
            break
    return idx


def encode_in_compartment(enc, text, comp):
    """Encode text using GPT-2 tokenizer, offset to compartment."""
    tokens = enc.encode(text)
    return [t + comp * ORIG_VOCAB for t in tokens]


def encode_mixed(enc, text, comps):
    """Encode text, assign each token to a compartment from the list (cycling)."""
    tokens = enc.encode(text)
    return [t + comps[i % len(comps)] * ORIG_VOCAB for i, t in enumerate(tokens)]


def decode_any_comp(enc, token_ids):
    """Decode tokens by modding out compartment offset."""
    orig_ids = [t % ORIG_VOCAB for t in token_ids]
    return enc.decode(orig_ids)


def comp_label(token_id):
    """Return which compartment a token belongs to."""
    return token_id // ORIG_VOCAB


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=str)
    p.add_argument("--prompt", type=str, default="Once upon a time, there was a little")
    p.add_argument("--c", type=int, default=8)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = ModelConfig(**ckpt["config"])
    model = LLaMANano(config).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    enc = tiktoken.get_encoding("gpt2")
    print(f"Model: {config.dim}d, {config.n_layers}L, vocab={config.vocab_size}")
    print(f"Checkpoint step: {ckpt.get('step', '?')}")
    print(f"Prompt: {args.prompt!r}")

    # === Mode 1: Single compartment generation ===
    print("\n" + "=" * 60)
    print("MODE 1: Single compartment (comp 0 and comp 3)")
    print("=" * 60)
    for comp in [0, 3]:
        tokens = encode_in_compartment(enc, args.prompt, comp)
        idx = torch.tensor([tokens], dtype=torch.long, device=args.device)
        with torch.no_grad():
            out = generate(model, idx, args.max_tokens, args.temperature, args.top_k,
                           restrict_to_comp=comp)
        text = decode_any_comp(enc, out[0].tolist())
        print(f"\n--- Comp {comp} ---")
        print(text)

    # === Mode 2: Mixed 2 compartments (0 and 1) ===
    print("\n" + "=" * 60)
    print("MODE 2: Prompt mixed comp 0 & 1 (alternating tokens)")
    print("=" * 60)
    tokens = encode_mixed(enc, args.prompt, [0, 1])
    prompt_comps = [comp_label(t) for t in tokens]
    print(f"  Prompt token compartments: {prompt_comps}")
    idx = torch.tensor([tokens], dtype=torch.long, device=args.device)

    # Generate without restricting — let model choose any compartment
    with torch.no_grad():
        out = generate(model, idx, args.max_tokens, args.temperature, args.top_k)
    all_toks = out[0].tolist()
    gen_comps = [comp_label(t) for t in all_toks[len(tokens):]]
    text = decode_any_comp(enc, all_toks)
    print(f"\n  Generated text (decoded via mod):")
    print(f"  {text}")
    comp_counts = {i: gen_comps.count(i) for i in range(args.c) if gen_comps.count(i) > 0}
    print(f"  Generated token compartments: {comp_counts}")

    # Also try restricting output to comp 0
    idx = torch.tensor([tokens], dtype=torch.long, device=args.device)
    with torch.no_grad():
        out = generate(model, idx, args.max_tokens, args.temperature, args.top_k,
                       restrict_to_comp=0)
    text = decode_any_comp(enc, out[0].tolist())
    print(f"\n  Same prompt, output restricted to comp 0:")
    print(f"  {text}")

    # === Mode 3: Mixed all 8 compartments ===
    print("\n" + "=" * 60)
    print("MODE 3: Prompt mixed all 8 compartments (random assignment)")
    print("=" * 60)
    rng = np.random.default_rng(42)
    base_tokens = enc.encode(args.prompt)
    random_comps = rng.integers(0, args.c, size=len(base_tokens)).tolist()
    tokens = [t + c * ORIG_VOCAB for t, c in zip(base_tokens, random_comps)]
    prompt_comps = [comp_label(t) for t in tokens]
    print(f"  Prompt token compartments: {prompt_comps}")
    idx = torch.tensor([tokens], dtype=torch.long, device=args.device)

    with torch.no_grad():
        out = generate(model, idx, args.max_tokens, args.temperature, args.top_k)
    all_toks = out[0].tolist()
    gen_comps = [comp_label(t) for t in all_toks[len(tokens):]]
    text = decode_any_comp(enc, all_toks)
    print(f"\n  Generated text (decoded via mod):")
    print(f"  {text}")
    comp_counts = {i: gen_comps.count(i) for i in range(args.c) if gen_comps.count(i) > 0}
    print(f"  Generated token compartments: {comp_counts}")

    # Restricted to comp 0
    idx = torch.tensor([tokens], dtype=torch.long, device=args.device)
    with torch.no_grad():
        out = generate(model, idx, args.max_tokens, args.temperature, args.top_k,
                       restrict_to_comp=0)
    text = decode_any_comp(enc, out[0].tolist())
    print(f"\n  Same prompt, output restricted to comp 0:")
    print(f"  {text}")


if __name__ == "__main__":
    main()
