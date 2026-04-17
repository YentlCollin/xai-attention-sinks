"""
End-to-end reproduction and extension of
    Zhang, Khan, Papyan (NeurIPS 2025)
    "Attention Sinks: A 'Catch, Tag, Release' Mechanism for Embeddings".

This script is the entry point for the experiments reported in the final
report.  It runs:

  1. Toy theoretical model -- training the 2-layer transformer on the
     sequence averaging task and verifying that the catch / tag / release
     mechanism emerges.
  2. LLM sink detection + variance explained on two HF models.
  3. Mass-mean probes on the cities dataset (tag vs. non-tag vs. full).
  4. Threshold sensitivity sweep for the sink metric.
  5. ViT experiments (cross-modality extension): sink counts + variance
     explained on ViT-B/16 pretrained on ImageNet.
  6. Sink-token taxonomy (the tokens that most often become sinks).

The script is organised as a set of callables so that individual
experiments can be run in isolation from a notebook.

Authors: Yentl Collin & Clement Dureuil (Team 20, MVA XAI 2025/2026).
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from sink_utils import compute_sink_scores, pca_color
from llm_experiments import DEFAULT_PROMPTS, run_model, run_threshold_sweep
from cities_dataset import build_prompts
from probes import (best_heads, capture_final_token_features,
                    run_probe_sweep)
from toy_model import TrainConfig, train_toy_model
import visualize as viz

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
LOGS = RESULTS / "logs"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Experiment 1 -- Theoretical model
# ===========================================================================
def experiment_toy():
    print("\n==> Experiment 1: toy theoretical model (Section 7).")
    cfg = TrainConfig(epochs=60, n_train=8192, batch_size=128,
                      lr=5e-2, weight_decay=1e-3, seed=0)
    model, hist, (te_t, te_v, te_y) = train_toy_model(cfg, verbose=True)
    # save history
    with open(LOGS / "toy_history.json", "w") as f:
        json.dump(hist, f, indent=2)
    # figures
    with torch.no_grad():
        pred, _ = model(te_t, te_v)
    viz.plot_toy_ctr(model, te_t, te_v)
    viz.plot_toy_fit(hist, pred.detach(), te_y)
    print("    toy model R^2:", hist["eval_r2"][-1])
    torch.save(model.state_dict(), LOGS / "toy_model.pt")
    return model, hist


# ===========================================================================
# Experiment 2 -- Quantifying catch / tag / release in LLMs
# ===========================================================================
def experiment_llm(model_names: Sequence[str], max_length: int = 48):
    print("\n==> Experiment 2: quantifying CTR on LLMs.")
    prompts = DEFAULT_PROMPTS
    sink_counts = {}
    var_expls = {}
    cached = {}
    for name in model_names:
        res = run_model(name, prompts=prompts, max_length=max_length,
                        save_dir=str(RESULTS))
        sink_counts[name] = res["sink_counts"]
        var_expls[name] = res["var_expl"]
        cached[name] = res
    viz.plot_sink_violin(sink_counts, out="llm_sink_counts.pdf")
    viz.plot_variance_box(var_expls, out="llm_variance_box.pdf")
    # per-model (L, H) variance heatmaps
    for name, ve in var_expls.items():
        slug = name.replace("/", "_")
        viz.plot_var_expl_heatmap(
            ve, title=f"{name}  --  mean variance explained by tags",
            out=f"{slug}_var_expl_heatmap.pdf",
        )
    # Save summary stats table.
    stats = {}
    for name in model_names:
        stats[name] = dict(
            mean_sinks=float(sink_counts[name].mean()),
            median_sinks=float(np.median(sink_counts[name])),
            mean_var_expl=float(var_expls[name].mean()),
            median_var_expl=float(np.median(var_expls[name])),
            n_layers=int(sink_counts[name].shape[0]),
            n_heads=int(sink_counts[name].shape[2]),
        )
    with open(LOGS / "llm_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    return cached, stats


def experiment_attn_heatmap(cached: Dict, model_name: str,
                            layer: int, head: int, prompt_idx: int = 0):
    res = cached[model_name]
    A = res["attn_by_layer"][layer][prompt_idx, head]
    tok_ids = res["tokens"][prompt_idx]
    tok = res["tokenizer"].convert_ids_to_tokens(tok_ids)
    slug = model_name.replace("/", "_")
    viz.plot_attention_heatmap(
        A, tokens=tok,
        title=f"{model_name}  layer {layer}  head {head}",
        out=f"{slug}_attn_L{layer}_H{head}.pdf",
    )


def experiment_pca_strip(cached: Dict, model_name: str, layer: int,
                         prompt_idx: int = 0, kind: str = "residual_out"):
    res = cached[model_name]
    cap_layer = res["captured"][layer]
    if kind == "residual_out":
        H = cap_layer.output_hidden[prompt_idx]      # (T, d_model)
    else:
        H = cap_layer.input_hidden[prompt_idx]
    tok_ids = res["tokens"][prompt_idx]
    tok = res["tokenizer"].convert_ids_to_tokens(tok_ids)
    colors = pca_color(H, n_components=3)
    slug = model_name.replace("/", "_")
    viz.plot_token_strip(
        tok, colors,
        title=f"{model_name}: PCA of residual stream @ layer {layer} ({kind})",
        out=f"{slug}_pca_strip_L{layer}_{kind}.pdf",
    )


# ===========================================================================
# Experiment 3 -- Mass-mean probes
# ===========================================================================
def experiment_probes(model_name: str = "gpt2", n: int = 600, split: int = 400):
    print("\n==> Experiment 3: mass-mean probes on cities.")
    prompts = build_prompts(n=n, seed=1)
    feats = capture_final_token_features(
        model_name, prompts, max_length=128, epsilon=0.2
    )
    res = run_probe_sweep(feats, split=split)
    best = best_heads(res, metric="z_tag", top=10)
    slug = model_name.replace("/", "_")
    # figure out grid size
    n_layers = max(k[0] for k in res.keys()) + 1
    n_heads = max(k[1] for k in res.keys()) + 1
    viz.plot_probe_heatmap(
        res, n_layers, n_heads, metric="z_tag",
        title=fr"{model_name}: $\theta_{{\rm tag}}$ validation accuracy",
        out=f"{slug}_probe_heatmap_tag.pdf",
    )
    viz.plot_probe_heatmap(
        res, n_layers, n_heads, metric="z_no_tag",
        title=fr"{model_name}: $\theta_{{\rm no\_tag}}$ validation accuracy",
        out=f"{slug}_probe_heatmap_ntg.pdf",
    )
    viz.plot_probe_heatmap(
        res, n_layers, n_heads, metric="z",
        title=fr"{model_name}: $\theta_{{\rm activation}}$ validation accuracy",
        out=f"{slug}_probe_heatmap_full.pdf",
    )
    viz.plot_probe_comparison(
        res, n_layers, n_heads,
        out=f"{slug}_probe_comparison.pdf",
        title=f"{model_name}: best per-layer probe accuracy by component",
    )

    # Save table
    serial = {f"{l}_{h}": v for (l, h), v in res.items()}
    with open(LOGS / f"probes_{slug}.json", "w") as f:
        json.dump(dict(results=serial,
                       best=[dict(layer=l, head=h, acc=a)
                             for (l, h), a in best]), f, indent=2)
    print("    top-3 tag probes:")
    for (l, h), acc in best[:3]:
        print(f"       layer {l:3d}  head {h:2d}   tag={acc:.3f}   "
              f"no_tag={res[(l,h)]['z_no_tag']:.3f}   "
              f"full={res[(l,h)]['z']:.3f}")
    return res, best


# ===========================================================================
# Experiment 4 -- Threshold sensitivity
# ===========================================================================
def experiment_threshold(cached: Dict):
    print("\n==> Experiment 4: threshold sweep.")
    thresholds = [0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
    sweep = {}
    for name, res in cached.items():
        sweep[name] = run_threshold_sweep(
            res["attn_by_layer"], res["values_by_layer"], thresholds
        )
    viz.plot_threshold_sensitivity(sweep, out="threshold_sensitivity.pdf")
    with open(LOGS / "threshold_sweep.json", "w") as f:
        json.dump(sweep, f, indent=2)
    return sweep


# ===========================================================================
# Experiment 5 -- Sink-token taxonomy
# ===========================================================================
def experiment_taxonomy(cached: Dict, epsilon: float = 0.2, topk: int = 15):
    print("\n==> Experiment 5: sink-token taxonomy.")
    taxonomies = {}
    for name, res in cached.items():
        tok_ids = res["tokens"]                  # (B, T)
        tokenizer = res["tokenizer"]
        counter = Counter()
        explained = {}
        for li, A in enumerate(res["attn_by_layer"]):
            V = res["values_by_layer"][li]
            B, H, T, _ = A.shape
            flat = A.view(B * H, T, T)
            alpha = compute_sink_scores(flat)     # (B*H, T)
            sink_mask = (alpha > epsilon).view(B, H, T)
            for b in range(B):
                # Aggregate over heads (any head flagging makes it a sink).
                any_sink = sink_mask[b].any(0)
                for t in range(T):
                    if any_sink[t].item():
                        tid = int(tok_ids[b, t].item())
                        if tid == tokenizer.pad_token_id:
                            continue
                        counter[tid] += 1
        # Decode top-k
        top = counter.most_common(topk)
        decoded = []
        for tid, cnt in top:
            tok = tokenizer.convert_ids_to_tokens(tid)
            decoded.append(dict(token_id=tid, token=tok, count=cnt))
        taxonomies[name] = decoded
    with open(LOGS / "taxonomy.json", "w") as f:
        json.dump(taxonomies, f, indent=2)
    return taxonomies


# ===========================================================================
# Experiment 6 -- Cross-modality: ViT
# ===========================================================================
def experiment_vit(n: int = 120, model_name: str = "vit_base_patch16_224"):
    print("\n==> Experiment 6: ViT cross-modality extension.")
    from vit_experiments import build_vision_examples, run_vit, ViTCapturer
    examples = build_vision_examples(n=n, seed=0)
    print(f"    built {len(examples)} CIFAR-10 images, binarised labels")
    t0 = time.time()
    out = run_vit(model_name, examples, batch_size=4, epsilon=0.2)
    print(f"    ViT forward+analysis done in {time.time() - t0:.1f}s")

    sink_counts = out["sink_counts"]                 # (L, N, H)
    var_expl = out["var_expl"]                       # (L, N, H)

    # Save numeric metrics.
    np.savez(RESULTS / "vit_metrics.npz",
             sink_counts=sink_counts, var_expl=var_expl)

    viz.plot_sink_violin({"ViT-B/16 (ImageNet)": sink_counts},
                          out="vit_sink_counts.pdf")
    viz.plot_variance_box({"ViT-B/16 (ImageNet)": var_expl},
                           out="vit_variance_box.pdf")
    viz.plot_var_expl_heatmap(
        var_expl, title="ViT-B/16: mean variance explained by tags",
        out="vit_var_expl_heatmap.pdf",
    )

    # ---- Mass-mean probing on CLS tag/no-tag features (binarised label) ----
    labels = out["labels"]
    # Keep "true" (label=1) vs "false" statements of object class:
    # transform to 'is the claimed class equal to an animal' binary task.
    # We use the feature at the CLS token and the original TRUE/FALSE label.
    from probes import train_mass_mean_probe, probe_accuracy
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(labels))
    n_tr = int(0.6 * len(labels))
    tr_idx = perm[:n_tr]; va_idx = perm[n_tr:]

    results = {}
    for b in range(out["n_blocks"]):
        for h in range(out["n_heads"]):
            key = (b, h)
            row = {}
            for name, feat in (("z_tag", out["feat_tag"]),
                                ("z_no_tag", out["feat_ntag"]),
                                ("z", out["feat_full"])):
                X = feat[key]
                try:
                    w, bias = train_mass_mean_probe(X[tr_idx], labels[tr_idx])
                    row[name] = probe_accuracy(w, bias, X[va_idx], labels[va_idx])
                except Exception:
                    row[name] = 0.5
            results[key] = row

    # Save + plot.
    viz.plot_probe_heatmap(
        results, out["n_blocks"], out["n_heads"], metric="z_tag",
        title=r"ViT-B/16: $\theta_{\rm tag}$ accuracy (CIFAR label match)",
        out="vit_probe_heatmap_tag.pdf",
    )
    viz.plot_probe_heatmap(
        results, out["n_blocks"], out["n_heads"], metric="z_no_tag",
        title=r"ViT-B/16: $\theta_{\rm no\_tag}$ accuracy (CIFAR label match)",
        out="vit_probe_heatmap_ntg.pdf",
    )
    viz.plot_probe_comparison(
        results, out["n_blocks"], out["n_heads"],
        out="vit_probe_comparison.pdf",
        title="ViT-B/16: best per-block probe accuracy by component",
    )

    serial = {f"{b}_{h}": v for (b, h), v in results.items()}
    with open(LOGS / "probes_vit.json", "w") as f:
        json.dump(serial, f, indent=2)

    print(f"    vit mean sinks = {sink_counts.mean():.3f}   "
          f"mean var expl = {var_expl.mean():.3f}")
    # summary
    with open(LOGS / "vit_stats.json", "w") as f:
        json.dump(dict(
            mean_sinks=float(sink_counts.mean()),
            mean_var_expl=float(var_expl.mean()),
            best_tag=max(results.values(), key=lambda v: v["z_tag"])["z_tag"],
            best_no_tag=max(results.values(), key=lambda v: v["z_no_tag"])
                                                          ["z_no_tag"],
            best_full=max(results.values(), key=lambda v: v["z"])["z"],
        ), f, indent=2)
    return out, results


# ===========================================================================
# Main
# ===========================================================================
def main():
    t0 = time.time()
    # --- 1. Toy model ---
    experiment_toy()

    # --- 2. LLMs ---
    # These are small but exhibit the CTR mechanism robustly.  We use
    # GPT-2 (117M, no QK norm, 12 layers) and distilgpt2 (6 layers, faster).
    model_names = ["gpt2", "distilgpt2"]
    cached, stats = experiment_llm(model_names, max_length=48)
    print(f"    LLM stats: {stats}")

    # --- quick attention-map + PCA strip visualisations ---
    for name in model_names:
        # pick a head with many sinks:
        sc = cached[name]["sink_counts"]        # (L, B, H)
        # For visualisation: use prompt 0, layer with highest mean sink count.
        mean_by_layer = sc.mean(axis=(1, 2))
        layer = int(np.argmax(mean_by_layer))
        head = int(np.argmax(sc[layer, 0]))
        experiment_attn_heatmap(cached, name, layer=layer, head=head,
                                prompt_idx=0)
        experiment_pca_strip(cached, name, layer=layer, prompt_idx=0,
                             kind="residual_out")
        experiment_pca_strip(cached, name, layer=layer, prompt_idx=0,
                             kind="residual_in")

    # --- 3. Mass-mean probes ---
    experiment_probes("gpt2", n=600, split=400)

    # --- 4. Threshold sensitivity ---
    experiment_threshold(cached)

    # --- 5. Taxonomy ---
    taxonomy = experiment_taxonomy(cached)
    print("    Taxonomy (top sink tokens):")
    for name, top in taxonomy.items():
        joined = ", ".join(f"{t['token']!r}({t['count']})" for t in top[:8])
        print(f"      {name}: {joined}")

    # --- 6. ViT extension ---
    experiment_vit(n=80)

    print(f"\n[done in {(time.time() - t0) / 60:.2f} minutes]")


if __name__ == "__main__":
    main()
