"""
Core utilities for detecting attention sinks and measuring the
'catch, tag, release' mechanism in transformer models.

Implements:
  - Sink detection metric (Eq. 1 of Zhang et al., 2025).
  - Variance explained by tags via PCA projection (Eq. 2).
  - Tag / non-tag decomposition of the attention-layer output.
  - Hooks to capture attention weights, value matrices, and
    residual-stream activations from HuggingFace models.

Authors: Yentl Collin & Clement Dureuil (Team 20, MVA XAI 2025-2026).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# 1.  Sink-detection metric (Eq. 1 in the paper)
# ---------------------------------------------------------------------------
def compute_sink_scores(attention: Tensor) -> Tensor:
    """
    Compute the sink score alpha_t for every token position t.

    Parameters
    ----------
    attention : (..., T, T) attention-probability matrix (causal, row-stochastic).
                The last two axes are (query, key); rows must sum to 1.

    Returns
    -------
    alpha : (..., T) tensor. alpha[..., t] =
            (1/(T-t+1)) * sum_{k>=t} A[..., k, t]
            using 1-based indexing to match the paper's definition.
    """
    T = attention.shape[-1]
    # Build a lower-triangular mask counting only queries k >= t.
    # mask[k, t] = 1  iff  k >= t  (0-indexed).
    device = attention.device
    idx = torch.arange(T, device=device)
    mask = (idx.unsqueeze(0) >= idx.unsqueeze(1))          # (T_q, T_k) wrong shape
    # We need queries >= keys, queries on axis -2, keys on axis -1:
    q_idx = idx.view(T, 1)
    k_idx = idx.view(1, T)
    keep = (q_idx >= k_idx).to(attention.dtype)            # (T_q, T_k)
    # For each column (key t), count the number of queries k with k >= t,
    # which is T - t (0-indexed) or T - t + 1 in 1-indexed language.
    col_counts = keep.sum(dim=0)                           # (T,)
    col_counts = torch.clamp(col_counts, min=1.0)
    masked_att = attention * keep                          # zero where k<t
    alpha = masked_att.sum(dim=-2) / col_counts            # (..., T)
    return alpha


def identify_sinks(attention: Tensor, epsilon: float = 0.2) -> Tensor:
    """
    Identify attention sinks using Eq. 1.

    Parameters
    ----------
    attention : (..., T, T) attention probabilities.
    epsilon   : threshold on the sink score.

    Returns
    -------
    mask : boolean tensor of shape (..., T). True where token is a sink.
    """
    return compute_sink_scores(attention) > epsilon


# ---------------------------------------------------------------------------
# 2.  Variance explained by tags (Eq. 2 in the paper)
# ---------------------------------------------------------------------------
def variance_explained_by_tags(
    values: Tensor,             # (T, d_head)  -- value rows V_{k,:}
    attention: Tensor,          # (T, T)       -- attention probs (causal)
    sink_mask: Tensor,          # (T,)         -- bool, True at sinks
) -> float:
    """
    For a single head, compute the fraction of the attention-head output
    Frobenius energy that lives in the subspace spanned by the tag rows.

    Returns
    -------
    var : scalar in [0, 1].
    """
    V_tag = values[sink_mask]                    # (n, d_head)
    AV = attention @ values                      # (T, d_head) head output
    denom = torch.linalg.norm(AV, ord="fro").clamp(min=1e-12)
    if V_tag.shape[0] == 0:
        return 0.0
    # Columns of Q form an orthonormal basis of row(V_tag).
    # (row subspace). Using SVD of V_tag.
    # U, S, Vh = svd(V_tag)  -> Vh rows span row-space.
    _, S, Vh = torch.linalg.svd(V_tag, full_matrices=False)
    rank = int((S > 1e-6 * S.max()).sum().item())
    if rank == 0:
        return 0.0
    basis = Vh[:rank]                            # (rank, d_head)
    proj = AV @ basis.T @ basis                  # project rows onto row(V_tag)
    num = torch.linalg.norm(proj, ord="fro")
    return float((num / denom).clamp(0.0, 1.0).item())


# ---------------------------------------------------------------------------
# 3.  Tag / Non-tag decomposition  (Section 4.2)
# ---------------------------------------------------------------------------
def decompose_tag_no_tag(
    attention: Tensor,          # (T, T)
    values: Tensor,             # (T, d_head)
    sink_scores: Optional[Tensor] = None,   # (T,)
    epsilon: float = 0.2,
    query_idx: int = -1,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Decompose the attention output z at one query position into the linear
    combination of value rows coming from sink tokens (tag) and from
    non-sink tokens (no_tag).

    Returns
    -------
    z       : full output (d_head,)
    z_tag   : component from sink tokens (d_head,)
    z_ntag  : component from non-sink tokens (d_head,)
    """
    if sink_scores is None:
        sink_scores = compute_sink_scores(attention)
    T = attention.shape[-1]
    row = attention[query_idx]                         # (T,)
    sink_mask = (sink_scores > epsilon).to(attention.dtype)
    z_tag = (row * sink_mask).unsqueeze(-1) * values    # (T, d_head) sum term
    z_ntag = (row * (1.0 - sink_mask)).unsqueeze(-1) * values
    z = row.unsqueeze(-1) * values
    return z.sum(0), z_tag.sum(0), z_ntag.sum(0)


# ---------------------------------------------------------------------------
# 4.  HuggingFace attention / value capture
# ---------------------------------------------------------------------------
@dataclass
class CapturedLayer:
    """Container for quantities captured from one attention layer."""
    attn: Optional[Tensor] = None            # (B, H, T, T)
    values: Optional[Tensor] = None          # (B, H, T, d_head)
    input_hidden: Optional[Tensor] = None    # (B, T, d_model) residual stream IN
    output_hidden: Optional[Tensor] = None   # (B, T, d_model) residual stream OUT


class AttentionCapturer:
    """
    Context manager that registers forward hooks to capture attention
    probabilities and value projections from every attention layer of a
    HuggingFace causal LM.

    The capturer makes zero assumptions about the exact model architecture
    beyond having a ``model.forward(..., output_attentions=True)`` interface.
    Value matrices are captured by hooking each layer's ``v_proj`` linear
    module (or its equivalent on the current model family).
    """

    def __init__(self, model, layer_getter: Optional[Callable] = None):
        self.model = model
        self.handles = []
        self.captured: Dict[int, CapturedLayer] = {}
        self.layer_getter = layer_getter or self._default_layer_getter

    # ---- Model-family-agnostic layer / module discovery ----
    @staticmethod
    def _default_layer_getter(model) -> List[torch.nn.Module]:
        """Return the list of transformer decoder layers for common archs."""
        candidates = [
            ("model", "layers"),
            ("transformer", "h"),
            ("model", "model", "layers"),
            ("gpt_neox", "layers"),
        ]
        for path in candidates:
            obj = model
            ok = True
            for attr in path:
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(obj, (list, torch.nn.ModuleList)):
                return list(obj)
        raise RuntimeError("Could not locate decoder layers for this model.")

    @staticmethod
    def _find_v_proj(block: torch.nn.Module) -> Optional[torch.nn.Module]:
        for name, m in block.named_modules():
            if name.endswith("v_proj"):
                return m
            if name.endswith("c_attn"):       # GPT-2 style packed qkv
                return m
        return None

    def __enter__(self):
        layers = self.layer_getter(self.model)
        n_heads = getattr(
            self.model.config,
            "num_attention_heads",
            getattr(self.model.config, "n_head", None),
        )
        head_dim = getattr(
            self.model.config,
            "head_dim",
            None,
        )
        if head_dim is None:
            hidden = getattr(self.model.config, "hidden_size",
                             getattr(self.model.config, "n_embd", None))
            head_dim = hidden // n_heads

        for li, block in enumerate(layers):
            self.captured[li] = CapturedLayer()

            # capture residual input / output
            def make_io_hook(i):
                def hook(mod, inp, out):
                    hidden = out[0] if isinstance(out, tuple) else out
                    self.captured[i].output_hidden = hidden.detach().cpu()
                    if isinstance(inp, tuple) and len(inp) >= 1:
                        self.captured[i].input_hidden = inp[0].detach().cpu()
                return hook

            self.handles.append(block.register_forward_hook(make_io_hook(li)))

            v_proj = self._find_v_proj(block)
            if v_proj is not None:
                def make_v_hook(i, is_packed: bool):
                    def hook(mod, inp, out):
                        v = out
                        if is_packed:
                            # GPT-2 c_attn packs q,k,v along last dim
                            v = v.chunk(3, dim=-1)[2]
                        # reshape (B, T, n_heads * head_dim) -> (B, H, T, head_dim)
                        B, T, _ = v.shape
                        v = v.view(B, T, n_heads, head_dim).permute(0, 2, 1, 3)
                        self.captured[i].values = v.detach().cpu()
                    return hook
                packed = "c_attn" in v_proj._get_name().lower() or \
                         any(n.endswith("c_attn") for n, _ in block.named_modules())
                # detect packed by module identity
                for name, m in block.named_modules():
                    if m is v_proj:
                        packed = name.endswith("c_attn")
                        break
                self.handles.append(
                    v_proj.register_forward_hook(make_v_hook(li, packed))
                )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        return False

    def store_attentions(self, attentions: Sequence[Tensor]):
        """Attach the output_attentions=True tensors to the captured struct."""
        for li, a in enumerate(attentions):
            if a is None:
                continue
            self.captured[li].attn = a.detach().cpu()


# ---------------------------------------------------------------------------
# 5.  PCA-based token coloring for qualitative visualizations
# ---------------------------------------------------------------------------
def pca_color(H: Tensor, n_components: int = 3) -> np.ndarray:
    """
    Project (T, d) activations onto their top-`n_components` principal
    components and rescale them to [0, 255] so they can be used as colours.

    Returns an (T, n_components) uint8 numpy array.
    """
    X = H.float().detach().cpu().numpy()
    X = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    comps = U[:, :k] * S[:k]
    mn = comps.min(0, keepdims=True)
    mx = comps.max(0, keepdims=True)
    rng = np.clip(mx - mn, 1e-8, None)
    out = (comps - mn) / rng                            # in [0,1]
    if k < 3:
        # duplicate channels until we have 3
        out = np.concatenate([out] + [out[:, :1]] * (3 - k), axis=1)
    return (out * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 6.  Helpers for per-head aggregation across many prompts
# ---------------------------------------------------------------------------
def aggregate_sink_counts(
    attn_by_layer: Sequence[Tensor],    # list of (B, H, T, T)
    epsilon: float = 0.2,
) -> np.ndarray:
    """
    Count, for every (layer, head), how many tokens are sinks in each example.

    Returns an array of shape (n_layers, n_heads, B).
    """
    out = []
    for a in attn_by_layer:
        B, H, T, _ = a.shape
        flat = a.reshape(B * H, T, T)
        alpha = compute_sink_scores(flat)
        n_sinks = (alpha > epsilon).sum(-1).view(B, H)
        out.append(n_sinks.numpy())
    return np.stack(out, axis=0)        # (L, B, H)


def aggregate_variance_explained(
    attn_by_layer: Sequence[Tensor],          # list of (B, H, T, T)
    values_by_layer: Sequence[Tensor],        # list of (B, H, T, d_head)
    epsilon: float = 0.2,
) -> np.ndarray:
    """
    Compute Eq. 2 for every (layer, head, example).
    Returns an array of shape (n_layers, B, n_heads).
    """
    L = len(attn_by_layer)
    out = []
    for li in range(L):
        A = attn_by_layer[li]          # (B, H, T, T)
        V = values_by_layer[li]        # (B, H, T, d_head)
        B, H, T, _ = A.shape
        row = np.zeros((B, H), dtype=np.float32)
        for b in range(B):
            for h in range(H):
                a = A[b, h]
                v = V[b, h]
                alpha = compute_sink_scores(a)
                sink_mask = alpha > epsilon
                row[b, h] = variance_explained_by_tags(v, a, sink_mask)
        out.append(row)
    return np.stack(out, axis=0)       # (L, B, H)
