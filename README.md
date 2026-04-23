# Compartmentalization and Sample Efficiency in Language Models

Code for studying how language models learn under compartmentalized tokenization — where the same training data is split across disjoint vocabulary subsets, simulating the effect of multiple tokenizers or languages.

## Setup

```bash
pip install -e .
pip install flash-attn --no-build-isolation  # optional, falls back to PyTorch SDPA
```

Data downloads automatically on first run.

## Structure

```
model.py                          # LLaMA-nano: 8-layer, 512-dim, RoPE, SwiGLU, RMSNorm
data/
  data.py                         # Download + tokenize TinyStories (GPT-2 BPE)
  data_compartment.py             # Offset-ID compartmentalization (same tokenizer, shifted IDs)
  data_variant_tokenizer.py       # Merge-drop tokenizer variants (different subword boundaries)
  data_translation.py             # Translation pairs for offset-ID
  data_variant_translation.py     # Translation/continuation/randmix for variant tokenizers
train/
  train_utils.py                  # Shared args, LR schedule, checkpointing
  train_compartment.py            # Base compartment training (supports DDP)
  train_infonce.py                # InfoNCE contrastive alignment
  train_variant_translation.py    # Translation, continuation, and random mixing modes
eval/
  eval_compartment.py             # Per-compartment validation loss
  eval_translation.py             # Translation quality evaluation
  eval_translation_loss.py        # Cross-compartment eval from validation split
  compute_grad_cosine.py          # Per-compartment gradient cosine similarity
analysis/
  tokenizer_variants.py           # Tokenizer variant statistics and examples
  generate_compartment.py         # Cross-compartment text generation
  generate_sweep.py               # Generation sweep across prompts and modes
  plot_grad_cosine.py             # Gradient cosine similarity plots
```

## Key Experiments

### Baseline: compartment scaling
```bash
# Train c=1 through c=10 with variant tokenizers (1.5x expansion)
CUDA_VISIBLE_DEVICES=0 python -m train.train_variant_translation \
    --c 8 --variant_tokenizer --target_expansion 1.5 \
    --trans_ratio 0 --batch_size 8 --grad_accum 16 \
    --out_dir out_c8_var_baseline --wandb_name c8_var_baseline
```

### InfoNCE contrastive alignment
```bash
CUDA_VISIBLE_DEVICES=0 python -m train.train_infonce \
    --c 8 --variant_tokenizer --target_expansion 1.5 \
    --infonce_lambda 1.0 --infonce_layer 3 --infonce_n 16 \
    --batch_size 8 --grad_accum 16 \
    --out_dir out_c8_var_infonce_l1 --wandb_name var_infonce_l1
```

### Translation data
```bash
CUDA_VISIBLE_DEVICES=0 python -m train.train_variant_translation \
    --c 8 --variant_tokenizer --target_expansion 1.5 \
    --trans_ratio 0.5 --trans_weight 5 --use_trans_tokens \
    --batch_size 8 --grad_accum 16 \
    --out_dir out_c8_var_trans50_w5 --wandb_name var_trans50_w5
```

### Continuation data
```bash
CUDA_VISIBLE_DEVICES=0 python -m train.train_variant_translation \
    --c 8 --variant_tokenizer --target_expansion 1.5 \
    --trans_ratio 0.5 --trans_weight 1 \
    --trans_mode continuation --trans_n_comps 2 \
    --batch_size 8 --grad_accum 16 \
    --out_dir out_c8_var_cont2_50_w1 --wandb_name var_cont2_50_w1
```

### Evaluation
```bash
# Per-compartment loss
python -m eval.eval_compartment checkpoint.pt --c 8

# Gradient cosine similarity
python -m eval.compute_grad_cosine

# Cross-compartment translation/continuation eval
python -m eval.eval_translation_loss checkpoint.pt --c 8 --variant_tokenizer
```

## Tokenizer Variants

Instead of using the same tokenizer with offset IDs, we create genuinely different tokenizations by dropping BPE merges:

```bash
# Analyze variant tokenizer properties
python -m analysis.tokenizer_variants --c 8 --target_expansion 1.5
```

Each compartment drops a different random subset of merges, controlled to the same target expansion ratio. The same word may be tokenized differently across compartments (e.g., "cherry" → 1 token in comp 2 but "c|h|erry" → 3 tokens in comp 0).

## Model

LLaMA-nano architecture: 8 layers, 8 heads, 512 dim, SwiGLU MLP, RMSNorm, RoPE, weight-tied embeddings. ~25.7M transformer parameters + c×50K embedding parameters.

## Hyperparameters

All experiments: AdamW (β1=0.9, β2=0.95), LR 6e-4 cosine → 6e-5, 2% warmup, weight decay 0.1, grad clip 1.0, effective batch 128 (8×16), 1 epoch (~7036 steps), bfloat16.
