"""Plot gradient cosine similarity from pre-computed data."""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype'] = 'none'
import matplotlib.pyplot as plt
import sys


def plot_baselines(data, out_path='gradient_cosine_baselines.svg'):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, 10))

    for c in range(10, 1, -1):
        key = f'c{c}_var_baseline'
        if key not in data:
            continue
        points = data[key]
        steps = [p['step'] for p in points]
        cosines = [p['grad_cosine'] for p in points]
        ax.plot(steps, cosines, '-o', markersize=4, label=f'c={c}',
                color=colors[c - 1], linewidth=2)

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='independent')
    ax.set_xlabel('Training step', fontsize=12)
    ax.set_ylabel('Gradient cosine similarity\n(avg pairwise, transformer body)', fontsize=11)
    ax.set_ylim(-0.1, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, format='svg')
    print(f'Saved {out_path}')
    plt.close()


def plot_interventions(data, out_path='gradient_cosine_interventions.svg'):
    fig, ax = plt.subplots(figsize=(7, 5))

    plot_order = [
        ('c8_var_baseline', 'baseline'),
        ('c8_var_infonce_l1', 'InfoNCE λ=1'),
        ('c8_var_infonce_l10', 'InfoNCE λ=10'),
        ('c8_var_trans50_w5_v2', 'translation 50% w5'),
    ]

    for key, label in plot_order:
        if key not in data:
            continue
        points = data[key]
        steps = [p['step'] for p in points]
        cosines = [p['grad_cosine'] for p in points]
        ax.plot(steps, cosines, '-o', markersize=4, label=label, linewidth=2)

    ax.set_xlabel('Training step', fontsize=12)
    ax.set_ylabel('Gradient cosine similarity\n(avg pairwise, transformer body)', fontsize=11)
    ax.set_ylim(None, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, format='svg')
    print(f'Saved {out_path}')
    plt.close()


if __name__ == "__main__":
    with open('figures/grad_cosine_data.json') as f:
        data = json.load(f)

    plot_baselines(data)
    plot_interventions(data)
