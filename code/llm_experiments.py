"""
Run the core catch-tag-release measurements on pretrained language models.

For each model we:
  1. tokenise a batch of prompts,
  2. capture attention probabilities and value matrices at every layer,
  3. compute the sink-score (Eq. 1) and variance explained by tags (Eq. 2),
  4. save numpy arrays + matplotlib figures.

Authors: Yentl Collin & Clement Dureuil (Team 20).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sink_utils import (
    AttentionCapturer,
    aggregate_sink_counts,
    aggregate_variance_explained,
    compute_sink_scores,
)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
DEFAULT_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "In a small village nestled between two mountains, there lived an old "
    "carpenter who was famous for building ornate wooden clocks.",
    "Large language models process information by attending to a few select "
    "tokens, a phenomenon known as attention sinking.",
    "Let's think step by step about how to solve this problem. First, we "
    "need to identify the relevant variables and constraints.",
    "The derivative of x squared is 2x. What is the derivative of x cubed?",
    "John met Mary at the park. She smiled. He waved back. They talked "
    "about life and the weather and many other things.",
    "The capital of France is Paris, and the capital of Germany is Berlin. "
    "The capital of Spain is Madrid.",
    "Once upon a time there was a little girl named Goldilocks who visited "
    "the house of the three bears in the forest.",
    "I laughed with friends until my stomach hurt. We wiped away tears of "
    "sadness and said nothing. I slammed my fist in anger on the table.",
    "The cat sat on the mat. Then the cat stood up. Finally, the cat left "
    "the room to find another spot to sit down on.",
    "Science is the systematic organisation of knowledge in the form of "
    "testable explanations and predictions about the universe around us.",
    "Write a short poem about autumn leaves falling gently to the ground "
    "in the late afternoon sunlight of a quiet October day.",
]


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def run_model(
    model_name: str,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    max_length: int = 64,
    device: str = "cpu",
    epsilon: float = 0.2,
    save_dir: str = "../results",
) -> Dict:
    """Run sink detection + variance explained on a single model."""

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "_")
    print(f"\n[{model_name}]  loading...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        attn_implementation="eager",            # needed for output_attentions
    ).to(device)
    model.eval()

    n_layers = len(AttentionCapturer(model).layer_getter(model))
    n_heads = getattr(model.config, "num_attention_heads",
                      getattr(model.config, "n_head", None))
    head_dim = getattr(model.config, "head_dim", None)
    if head_dim is None:
        hidden = getattr(model.config, "hidden_size",
                         getattr(model.config, "n_embd", None))
        head_dim = hidden // n_heads

    print(f"    layers={n_layers}  heads={n_heads}  head_dim={head_dim}")

    # Tokenise
    inp = tokenizer(
        list(prompts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    with AttentionCapturer(model) as cap:
        with torch.no_grad():
            out = model(
                **inp,
                output_attentions=True,
                use_cache=False,
            )
        cap.store_attentions(out.attentions)

    # Collect attention and value tensors.
    attn_by_layer = []
    values_by_layer = []
    for li in range(n_layers):
        a = cap.captured[li].attn
        v = cap.captured[li].values
        if a is None or v is None:
            continue
        attn_by_layer.append(a)
        values_by_layer.append(v)

    # Compute metrics.
    sink_counts = aggregate_sink_counts(attn_by_layer, epsilon=epsilon)
    var_expl = aggregate_variance_explained(
        attn_by_layer, values_by_layer, epsilon=epsilon
    )

    # Save.
    out_path = save_dir / f"{slug}_metrics.npz"
    np.savez(
        out_path,
        sink_counts=sink_counts,
        var_expl=var_expl,
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=head_dim,
        epsilon=epsilon,
    )
    print(f"    saved -> {out_path}")
    print(f"    mean sinks/head = {sink_counts.mean():.3f}   "
          f"mean var-expl = {var_expl.mean():.3f}")

    return dict(
        model_name=model_name,
        n_layers=n_layers,
        n_heads=n_heads,
        sink_counts=sink_counts,
        var_expl=var_expl,
        attn_by_layer=attn_by_layer,
        values_by_layer=values_by_layer,
        captured=cap.captured,
        tokens=inp["input_ids"],
        tokenizer=tokenizer,
        model=model,
    )


def run_threshold_sweep(
    attn_by_layer: List[torch.Tensor],
    values_by_layer: List[torch.Tensor],
    thresholds: Sequence[float] = (0.03, 0.04, 0.05, 0.06, 0.08, 0.1,
                                    0.15, 0.2, 0.3, 0.4),
) -> Dict[float, Dict[str, float]]:
    """Recompute sink counts and variance-explained for a range of epsilons."""
    results = {}
    for eps in thresholds:
        counts = aggregate_sink_counts(attn_by_layer, epsilon=eps)
        var = aggregate_variance_explained(
            attn_by_layer, values_by_layer, epsilon=eps
        )
        results[float(eps)] = dict(
            mean_count=float(counts.mean()),
            mean_var=float(var.mean()),
        )
    return results


if __name__ == "__main__":
    # Tiny sanity-check run.
    results = run_model("gpt2", prompts=DEFAULT_PROMPTS[:4], max_length=32)
    print(json.dumps({k: v for k, v in results.items()
                      if k in ("model_name", "n_layers", "n_heads")}, indent=2))
