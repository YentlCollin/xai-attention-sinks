# Reproducing and Extending *Attention Sinks: A "Catch, Tag, Release" Mechanism for Embeddings*

**MVA — Explainable AI 2025/2026 — Team 20**
Yentl Collin & Clement Dureuil
`yentl.collin@eleves.enpc.fr`

This repository is our final project for the MVA XAI course. It is a full
reimplementation and cross-modality extension of

> Zhang, Khan, Papyan (NeurIPS 2025).
> *Attention Sinks: A 'Catch, Tag, Release' Mechanism for Embeddings.*
> arXiv:2502.00919.

The paper has no public code, so we reimplement the empirical pipeline
from scratch, reproduce the qualitative claims on two small open
language models (GPT-2, DistilGPT-2), and then extend the methodology to
a Vision Transformer (ViT-B/16) on CIFAR-10.

## Repository layout

```
code/
  sink_utils.py         # sink score, variance-explained, tag decomposition, HF AttentionCapturer
  toy_model.py          # 2-layer transformer of Theorem 7.1 (sequence averaging)
  cities_dataset.py     # hand-curated 112 (city, country) pairs + prompt builder
  probes.py             # mass-mean probe fitting and sweep
  vit_experiments.py    # timm ViT attention capture + CIFAR-10 cross-modality pipeline
  llm_experiments.py    # single-model evaluation and threshold sweep
  visualize.py          # every figure in the report
  run_all.py            # end-to-end driver
report/
  report.tex            # LaTeX source
  report.pdf            # compiled 10-page report
  references.bib        # BibTeX
results/
  figures/              # all PDF figures referenced by the report
  logs/                 # JSON logs of every experiment
  *.npz                 # numerical outputs per model
sink paper.pdf          # the paper (for convenience)
```

## Running the experiments

```bash
cd code/
python run_all.py
```

This runs, in order: the toy 2-layer model training, the GPT-2 and
DistilGPT-2 sink analyses, mass-mean probes on the Cities dataset,
the threshold sensitivity sweep, the sink-token taxonomy, and the ViT
cross-modality experiment. All figures and logs are written under
`results/`. Total runtime on a 2023 Apple M2 laptop is about
**25 minutes**, no GPU required.

## Rebuilding the PDF

```bash
cd report/
tectonic report.tex
```

(Any modern LaTeX distribution with `amsmath`, `subcaption`, `natbib`,
`enumitem`, `hyperref`, `cleveref`, and `placeins` also works.)

## Dependencies

```
torch  >= 2.1
transformers  >= 4.40
timm  >= 1.0
numpy, scipy, scikit-learn, matplotlib
```

## Reproducibility notes

- All random seeds are fixed (default `seed=0`).
- The toy-model experiment draws input values uniformly from `[-1, 1]`
  and uses the sign convention `e_[SEP] = [s_num, -s_tag]` so that
  `[SEP]` is a functional attention sink.
- The Cities probe sweep uses 600 prompts (400 train / 200 val) and
  evaluates every (layer, head) pair of GPT-2.
- The ViT experiment uses 80 balanced CIFAR-10 images with binarised
  label-match targets.

## Key findings

1. **Toy model.** With the correct sign convention, the 2-layer
   transformer reliably reaches `R² > 0.99` on the sequence averaging
   task from any tested `s_tag` initialisation (Table 5 of the report).
2. **Language.** On GPT-2, we recover the paper's characteristic
   signature at `ε = 0.2`: `~1.12` sinks per head, `~54%` variance
   explained by tags (Table 1).
3. **Tag probe.** On GPT-2 / Cities, the tag-only mass-mean probe
   dominates the non-tag probe (81% vs 62% at `ε = 0.1`, Table 2),
   confirming the paper's headline finding at a smaller scale.
4. **Vision.** On ViT-B/16 / CIFAR-10, sinks do emerge but are sparser
   than in language (mean 0.44/head) and the CLS-tag probe is
   *outperformed* by the non-tag probe — we discuss why in §6.

## License

MIT. Cite the paper above for the scientific content.
