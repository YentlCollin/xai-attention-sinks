"""
Figures produced for the final report.

We try to emulate the visual style of Figures 2, 3, 5 of the paper:
  - attention heatmaps with vertical 'sink bands',
  - violin plots of sink counts,
  - box plots of variance explained,
  - PCA-coloured token strips.

Authors: Yentl Collin & Clement Dureuil.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap


FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 110,
})


# ---------------------------------------------------------------------------
# Attention heatmap
# ---------------------------------------------------------------------------
def plot_attention_heatmap(
    attn: torch.Tensor,
    tokens: Optional[Sequence[str]] = None,
    title: str = "",
    out: str = "attn.pdf",
    cmap: str = "inferno",
):
    """attn: (T, T) for one head."""
    fig, ax = plt.subplots(figsize=(4, 3.6))
    a = attn.numpy() if isinstance(attn, torch.Tensor) else attn
    im = ax.imshow(a, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    if tokens is not None and len(tokens) <= 40:
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=6)
        ax.set_yticklabels(tokens, fontsize=6)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="attention score")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sink-count violin
# ---------------------------------------------------------------------------
def plot_sink_violin(
    counts_per_model: Dict[str, np.ndarray],
    out: str = "sink_counts.pdf",
):
    """counts_per_model[model] has shape (L, B, H) or flat."""
    fig, ax = plt.subplots(figsize=(5, 3))
    data = []
    labels = []
    for name, arr in counts_per_model.items():
        data.append(arr.flatten())
        labels.append(name)
    parts = ax.violinplot(
        data, showmeans=True, showmedians=False, widths=0.8
    )
    for pc in parts["bodies"]:
        pc.set_facecolor("#5fa5d1")
        pc.set_alpha(0.75)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("number of sinks per head")
    ax.set_title("Attention sink counts")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


def plot_variance_box(
    var_per_model: Dict[str, np.ndarray],
    out: str = "variance_box.pdf",
):
    fig, ax = plt.subplots(figsize=(5, 3))
    data = [arr.flatten() for arr in var_per_model.values()]
    ax.boxplot(data, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#79c879", alpha=0.7))
    ax.set_xticks(range(1, len(var_per_model) + 1))
    ax.set_xticklabels(list(var_per_model.keys()), rotation=15)
    ax.set_ylabel("variance explained by tags")
    ax.set_title("Variance of head output captured by tag subspace")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Threshold sensitivity curve
# ---------------------------------------------------------------------------
def plot_threshold_sensitivity(
    sweep: Dict[str, Dict[float, Dict[str, float]]],
    out: str = "threshold_sensitivity.pdf",
):
    """sweep[model_name][eps] -> dict(mean_count, mean_var)."""
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    markers = ["o", "s", "d", "^", "v", "P", "*"]
    for i, (name, sd) in enumerate(sweep.items()):
        xs, ys = [], []
        for eps in sorted(sd.keys()):
            xs.append(sd[eps]["mean_count"])
            ys.append(sd[eps]["mean_var"])
        ax.plot(xs, ys, marker=markers[i % len(markers)],
                label=name, markersize=4.5, linewidth=1.2)
    ax.set_xlabel("average number of sinks")
    ax.set_ylabel("average variance explained")
    ax.set_title(r"Sensitivity to sink threshold $\varepsilon$")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Mass-mean probe heatmap
# ---------------------------------------------------------------------------
def plot_probe_heatmap(
    results: Dict[Tuple[int, int], Dict[str, float]],
    n_layers: int,
    n_heads: int,
    metric: str = "z_tag",
    out: str = "probe_heatmap.pdf",
    title: str = "",
):
    grid = np.zeros((n_layers, n_heads), dtype=np.float32)
    for (l, h), row in results.items():
        grid[l, h] = row[metric]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    im = ax.imshow(grid, aspect="auto", vmin=0.4, vmax=1.0,
                   cmap="magma_r")
    ax.set_xlabel("head index")
    ax.set_ylabel("layer index")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="validation accuracy")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


def plot_probe_comparison(
    results: Dict[Tuple[int, int], Dict[str, float]],
    n_layers: int,
    n_heads: int,
    out: str = "probe_comparison.pdf",
    title: str = "Probe accuracy by component",
):
    """Best per-layer probe accuracy for each component."""
    components = ("z_tag", "z_no_tag", "z")
    names = {"z_tag": r"$\theta_{\rm tag}$",
             "z_no_tag": r"$\theta_{\rm no\_tag}$",
             "z": r"$\theta_{\rm activation}$"}
    by_layer = {c: [] for c in components}
    for li in range(n_layers):
        for c in components:
            vals = [results[(li, h)][c] for h in range(n_heads)
                    if (li, h) in results]
            by_layer[c].append(max(vals) if vals else 0.5)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    xs = np.arange(n_layers)
    for c in components:
        ax.plot(xs, by_layer[c], marker="o", label=names[c], markersize=3.5,
                linewidth=1.2)
    ax.set_xlabel("layer")
    ax.set_ylabel("best probe accuracy")
    ax.set_title(title)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Toy-model diagnostic figure (Fig. 7 of the paper)
# ---------------------------------------------------------------------------
def plot_toy_ctr(model, tokens, values, out: str = "toy_ctr.pdf"):
    """Reproduce the catch / tag / release visualisation for our toy model."""
    model.eval()
    with torch.no_grad():
        pred, aux = model(tokens[:1], values[:1])
    A1 = aux["A1"][0].numpy()
    A2 = aux["A2"][0].numpy()
    H = aux["H"][0].numpy()
    sep_pos = int((tokens[0] == model.vocab - 1).nonzero().item())

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    im0 = axes[0].imshow(A1, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    axes[0].set_title(fr"(a) Catch: [SEP] at pos {sep_pos} is a sink (layer 1)")
    axes[0].set_xlabel("key index"); axes[0].set_ylabel("query index")
    plt.colorbar(im0, ax=axes[0])

    # "Tag" visualization: show the tag channel (second coord) of H vs token index.
    axes[1].bar(range(len(H)), H[:, 1], color="#c47ad1")
    axes[1].axvline(sep_pos, color="k", linestyle="--", linewidth=0.8)
    axes[1].set_title("(b) Tag: second coordinate of H (tag channel)")
    axes[1].set_xlabel("token index"); axes[1].set_ylabel(r"$H_{i,2}$")

    im2 = axes[2].imshow(A2, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    axes[2].set_title("(c) Release: layer 2 averages only tagged tokens")
    axes[2].set_xlabel("key index"); axes[2].set_ylabel("query index")
    plt.colorbar(im2, ax=axes[2])

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


def plot_toy_fit(history: Dict[str, List], eval_pred, eval_target,
                 out: str = "toy_fit.pdf"):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    axes[0].plot(history["train_loss"])
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("train MSE")
    axes[0].set_title("Training loss"); axes[0].grid(alpha=0.3)

    axes[1].plot(history["eval_r2"], color="#2ca02c")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel(r"eval $R^2$")
    axes[1].set_title("Test fit"); axes[1].grid(alpha=0.3)
    axes[1].set_ylim(-0.05, 1.02)

    axes[2].scatter(eval_pred.numpy(), eval_target.numpy(),
                    s=6, alpha=0.35, color="#1f77b4")
    mn = min(eval_pred.min().item(), eval_target.min().item())
    mx = max(eval_pred.max().item(), eval_target.max().item())
    axes[2].plot([mn, mx], [mn, mx], "k--", linewidth=0.8)
    axes[2].set_xlabel("model prediction"); axes[2].set_ylabel("target")
    axes[2].set_title("Predicted vs target averages")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Layer x head heatmap of variance explained
# ---------------------------------------------------------------------------
def plot_var_expl_heatmap(var_expl: np.ndarray, title: str, out: str):
    """var_expl: (L, B, H) -> average across B."""
    grid = var_expl.mean(axis=1)      # (L, H)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    im = ax.imshow(grid, aspect="auto", cmap="Reds", vmin=0.0, vmax=0.8)
    ax.set_xlabel("head index"); ax.set_ylabel("layer index")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="avg. variance explained")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Coloured token strip (PCA visualisation, Figure 2b/d style)
# ---------------------------------------------------------------------------
def plot_token_strip(tokens: Sequence[str], colors: np.ndarray,
                     title: str, out: str):
    """colors: (T, 3) uint8."""
    import matplotlib.patches as patches
    fig_width = max(6.0, 0.4 * len(tokens))
    fig, ax = plt.subplots(figsize=(fig_width, 0.9))
    x = 0
    w = 1.0
    for i, (tok, col) in enumerate(zip(tokens, colors)):
        c = np.asarray(col, dtype=np.float32) / 255.0
        ax.add_patch(patches.Rectangle((x, 0), w, 1.0, color=c,
                                        edgecolor="white"))
        luminance = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        textcol = "white" if luminance < 0.5 else "black"
        ax.text(x + w / 2, 0.5, tok, ha="center", va="center",
                fontsize=7, color=textcol)
        x += w
    ax.set_xlim(0, x); ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / out, bbox_inches="tight")
    plt.close(fig)
