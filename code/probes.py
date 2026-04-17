"""
Mass-mean probes on the cities dataset (Section 4 of the paper).

For a given (layer, head) we extract, at the final period token of every
prompt:

    z        = full attention-head output    (d_head,)
    z_tag    = sum of  A_{t,k} * V_{k,:}     over sink keys k
    z_no_tag = sum over non-sink keys

Then mass-mean probes following Marks & Tegmark (2024):

    theta(z) = sigma( z^T  Sigma^{-1} (mu_+ - mu_-) )

are fit on each of {z_tag, z_no_tag, z_activation=z} and evaluated on a
held-out half of the dataset.

Authors: Yentl Collin & Clement Dureuil.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cities_dataset import CitiesPrompt, build_prompts
from sink_utils import AttentionCapturer, compute_sink_scores


def capture_final_token_features(
    model_name: str,
    prompts: List[CitiesPrompt],
    device: str = "cpu",
    max_length: int = 128,
    epsilon: float = 0.2,
):
    """
    Return per-prompt features extracted at the final period token of each
    prompt, for every (layer, head).

    The returned dict has the shape:
        {
            (layer, head): {
                'z':        np.ndarray (N, d_head),
                'z_tag':    np.ndarray (N, d_head),
                'z_no_tag': np.ndarray (N, d_head),
                'label':    np.ndarray (N,),
                'pos':      np.ndarray (N,)    # token index of the target
            }
        }
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    texts = [p.text for p in prompts]
    labels = np.array([p.label for p in prompts], dtype=np.int64)

    inp = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    # Find the "target" token for every example: the FINAL non-pad token,
    # which is the trailing colon of "This statement is:".
    attn_mask = inp["attention_mask"]
    lengths = attn_mask.sum(-1).cpu().numpy()    # (N,)
    target_pos = lengths - 1                     # 0-indexed

    with AttentionCapturer(model) as cap:
        with torch.no_grad():
            out = model(
                **inp,
                output_attentions=True,
                use_cache=False,
            )
        cap.store_attentions(out.attentions)

    feats = {}
    n_layers = len(cap.captured)
    N = len(prompts)
    for li in range(n_layers):
        A = cap.captured[li].attn                 # (N, H, T, T)
        V = cap.captured[li].values               # (N, H, T, d_head)
        if A is None or V is None:
            continue
        H = A.shape[1]
        d_head = V.shape[-1]
        for h in range(H):
            z_all = np.zeros((N, d_head), dtype=np.float32)
            z_tag = np.zeros((N, d_head), dtype=np.float32)
            z_ntg = np.zeros((N, d_head), dtype=np.float32)
            for i in range(N):
                t = int(target_pos[i])
                a = A[i, h, :t+1, :t+1]           # (T_eff, T_eff) causal
                v = V[i, h, :t+1]                 # (T_eff, d_head)
                alpha = compute_sink_scores(a)    # (T_eff,)
                sink_mask = (alpha > epsilon).to(a.dtype)
                # attention row of query t over all keys up to t:
                row = a[-1]                       # (T_eff,)
                z_all[i] = (row.unsqueeze(-1) * v).sum(0).numpy()
                z_tag[i] = ((row * sink_mask).unsqueeze(-1) * v).sum(0).numpy()
                z_ntg[i] = ((row * (1.0 - sink_mask))
                            .unsqueeze(-1) * v).sum(0).numpy()
            feats[(li, h)] = dict(
                z=z_all, z_tag=z_tag, z_no_tag=z_ntg,
                label=labels, pos=target_pos,
            )

    return feats


def train_mass_mean_probe(
    X: np.ndarray,
    y: np.ndarray,
    ridge: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit a regularised mass-mean probe  theta(z) = sigma(z^T Sigma^{-1}(mu+ - mu-)).

    Returns the weight vector  w = Sigma^{-1}(mu_+ - mu_-)  and the bias term
    b such that decision = sigmoid(w.x + b) with threshold 0.5.
    """
    X_pos = X[y == 1]
    X_neg = X[y == 0]
    if len(X_pos) == 0 or len(X_neg) == 0:
        raise ValueError("need both classes for mass-mean probe")
    mu_p = X_pos.mean(0)
    mu_n = X_neg.mean(0)
    # pooled within-class covariance
    Xc = np.concatenate([X_pos - mu_p, X_neg - mu_n], axis=0)
    d = X.shape[1]
    Sigma = (Xc.T @ Xc) / max(Xc.shape[0] - 2, 1)
    Sigma = Sigma + ridge * np.eye(d)
    try:
        w = np.linalg.solve(Sigma, mu_p - mu_n)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(Sigma) @ (mu_p - mu_n)
    # Choose bias so that decision boundary is the midpoint between class means.
    mid = 0.5 * (mu_p + mu_n)
    b = -float(w @ mid)
    return w, b


def probe_accuracy(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray) -> float:
    scores = X @ w + b
    pred = (scores > 0).astype(np.int64)
    return float((pred == y).mean())


def run_probe_sweep(
    feats: Dict[Tuple[int, int], Dict],
    split: int = 400,
    seed: int = 0,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """Fit + evaluate three probes for every (layer, head). 80/20-ish split."""
    rng = np.random.default_rng(seed)
    any_key = next(iter(feats))
    N = feats[any_key]["label"].shape[0]
    perm = rng.permutation(N)
    train_idx = perm[:split]
    val_idx = perm[split:]

    results = {}
    for key, d in feats.items():
        y_tr = d["label"][train_idx]
        y_va = d["label"][val_idx]
        row = {}
        for name in ("z_tag", "z_no_tag", "z"):
            X = d[name]
            w, b = train_mass_mean_probe(X[train_idx], y_tr)
            row[name] = probe_accuracy(w, b, X[val_idx], y_va)
        results[key] = row
    return results


def best_heads(results: Dict[Tuple[int, int], Dict[str, float]],
               metric: str = "z_tag",
               top: int = 5) -> List[Tuple[Tuple[int, int], float]]:
    ranked = sorted(results.items(), key=lambda kv: kv[1][metric], reverse=True)
    return [(k, v[metric]) for k, v in ranked[:top]]


if __name__ == "__main__":
    prompts = build_prompts(n=60, seed=0)
    feats = capture_final_token_features(
        "gpt2", prompts, max_length=128, epsilon=0.2
    )
    res = run_probe_sweep(feats, split=40)
    best = best_heads(res)
    print("top heads (by tag-probe accuracy):")
    for (l, h), acc in best:
        print(f"  layer {l:3d}  head {h:2d}   "
              f"tag={res[(l,h)]['z_tag']:.3f}  "
              f"ntg={res[(l,h)]['z_no_tag']:.3f}  "
              f"full={res[(l,h)]['z']:.3f}")
