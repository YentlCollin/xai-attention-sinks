"""
Minimal 2-layer transformer trained on the sequence-averaging task of
Section 7 of the paper.  The objective is to read a sequence of real
numbers x_1, ..., x_T with a special [SEP] token at a random position t
and to predict  (1/(T-t)) * sum_{i>t} x_i.

The purpose of this implementation is to empirically verify Theorem 7.1:
the 'catch, tag, release' mechanism emerges naturally from gradient
descent even without any architectural bias.

Authors: Yentl Collin & Clement Dureuil.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SingleHeadCausalAttention(nn.Module):
    """Attention with a single head, no bias, no dropout, no output proj."""

    def __init__(self, d_in: int, d_v: int = 2, use_qk: bool = True):
        super().__init__()
        self.use_qk = use_qk
        if use_qk:
            self.Wq = nn.Parameter(torch.randn(d_in, d_in) * 0.1)
            self.Wk = nn.Parameter(torch.randn(d_in, d_in) * 0.1)
        self.Wv = nn.Parameter(torch.randn(d_in, d_v) * 0.1)

    def forward(
        self, x: torch.Tensor, x_kv: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x    : (B, T, d_in)  -- queries
        x_kv : (B, T, d_in)  -- keys/values (if None, self-attention)

        Returns
        -------
        out  : (B, T, d_v)
        attn : (B, T, T) attention probabilities (causal)
        """
        B, T, _ = x.shape
        kv = x_kv if x_kv is not None else x
        if self.use_qk:
            q = x @ self.Wq
            k = kv @ self.Wk
        else:
            q = x
            k = kv
        v = kv @ self.Wv
        logits = q @ k.transpose(-1, -2)                   # (B, Tq, Tk)
        Tq, Tk = logits.shape[-2], logits.shape[-1]
        mask = torch.triu(torch.ones(Tq, Tk, device=x.device), diagonal=1).bool()
        logits = logits.masked_fill(mask, float("-inf"))
        attn = F.softmax(logits, dim=-1)
        out = attn @ v                                     # (B, Tq, d_v)
        return out, attn


class ToyCTRModel(nn.Module):
    """
    Two-layer transformer in the style of Theorem 7.1.

    Embeddings
    ----------
    Integer tokens 0..V-1 where V-1 is reserved for [SEP].
    Each number token i is embedded as  [i, -1]  (2-dim).
    [SEP] is embedded as  [s_num, s_tag]  with s_num, s_tag learnable.

    The model layers apply:
        H = Attention1(E, E, E W_V^1) + E
        f = Attention2(H_T Wq2, H Wk2, H W_V^2)

    We keep the model 2-dimensional (as in the paper) so that the first
    coordinate represents numerical content and the second coordinate is a
    "tag" channel.
    """

    def __init__(self, seq_len: int = 16, vocab: int = 257):
        super().__init__()
        self.seq_len = seq_len
        self.vocab = vocab                # last index is [SEP]
        self.d = 2

        self.s_num = nn.Parameter(torch.tensor(0.0))
        self.s_tag = nn.Parameter(torch.tensor(10.0))

        self.attn1 = SingleHeadCausalAttention(d_in=self.d, d_v=self.d,
                                                use_qk=False)
        self.attn2 = SingleHeadCausalAttention(d_in=self.d, d_v=self.d,
                                                use_qk=True)

    def embed(self, tokens: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """
        tokens : (B, T) ints; value self.vocab-1 indicates [SEP].
        values : (B, T) floats; the numerical value (ignored at [SEP]).

        Embeddings follow the construction of \\citet{zhang2025sinks}:
            e_i      = [x_i, -1]        (for number tokens i != t)
            e_[SEP]  = [s_num, -s_tag]  (so that  e_i^T e_[SEP] = s_tag
                                         with s_num=0).
        """
        B, T = tokens.shape
        is_sep = (tokens == self.vocab - 1)
        e_first = torch.where(is_sep, self.s_num.expand_as(values), values)
        e_second = torch.where(
            is_sep,
            (-self.s_tag).expand_as(values),        # note the sign
            torch.full_like(values, -1.0),
        )
        return torch.stack([e_first, e_second], dim=-1)     # (B, T, 2)

    def forward(
        self, tokens: torch.Tensor, values: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Returns the scalar prediction (B,) together with auxiliary
        quantities used for visualization.
        """
        E = self.embed(tokens, values)                      # (B, T, 2)
        attn1_out, A1 = self.attn1(E)                       # (B, T, 2)
        H = attn1_out + E                                   # residual

        # Query only the last token, but we still compute full attn for viz.
        out2, A2 = self.attn2(H)
        # Prediction read from the last token's first coordinate:
        pred = out2[:, -1, 0]
        aux = dict(E=E, H=H, A1=A1, A2=A2, out2=out2)
        return pred, aux


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def make_batch(
    batch_size: int,
    seq_len: int = 16,
    vocab: int = 257,
    min_val: float = -1.0,
    max_val: float = 1.0,
    sep_min_pos: int = 2,
    sep_max_pos: int = None,
    device: str = "cpu",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a batch of  (tokens, values, target)  triples.
    """
    if rng is None:
        rng = np.random.default_rng()
    if sep_max_pos is None:
        sep_max_pos = seq_len - 2
    sep_pos = rng.integers(sep_min_pos, sep_max_pos + 1, size=batch_size)
    values = rng.uniform(min_val, max_val, size=(batch_size, seq_len))
    tokens = np.zeros((batch_size, seq_len), dtype=np.int64)
    targets = np.zeros(batch_size, dtype=np.float32)
    for b in range(batch_size):
        t = int(sep_pos[b])
        tokens[b, t] = vocab - 1                            # [SEP]
        # target = average of values[t+1:]
        after = values[b, t + 1:]
        targets[b] = after.mean() if len(after) > 0 else 0.0
        values[b, t] = 0.0                                  # [SEP] has no number
    return (
        torch.tensor(tokens, device=device),
        torch.tensor(values, dtype=torch.float32, device=device),
        torch.tensor(targets, dtype=torch.float32, device=device),
    )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    seq_len: int = 16
    vocab: int = 257
    n_train: int = 8192
    n_eval: int = 2048
    epochs: int = 50
    batch_size: int = 256
    lr: float = 5e-2
    weight_decay: float = 1e-3
    seed: int = 0


def train_toy_model(cfg: TrainConfig, verbose: bool = True):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    model = ToyCTRModel(seq_len=cfg.seq_len, vocab=cfg.vocab)
    opt = torch.optim.AdamW(model.parameters(),
                            lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    n_batches = cfg.n_train // cfg.batch_size
    history = dict(train_loss=[], eval_r2=[], s_tag=[], s_num=[])

    # Pre-generate a fixed eval set so curves are comparable.
    eval_tokens, eval_values, eval_targets = make_batch(
        cfg.n_eval, seq_len=cfg.seq_len, vocab=cfg.vocab, rng=rng
    )

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for _ in range(n_batches):
            toks, vals, tgt = make_batch(
                cfg.batch_size, seq_len=cfg.seq_len, vocab=cfg.vocab, rng=rng
            )
            pred, _ = model(toks, vals)
            loss = F.mse_loss(pred, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()

        model.eval()
        with torch.no_grad():
            epred, _ = model(eval_tokens, eval_values)
            ss_res = ((epred - eval_targets) ** 2).sum().item()
            ss_tot = ((eval_targets - eval_targets.mean()) ** 2).sum().item()
            r2 = 1.0 - ss_res / max(ss_tot, 1e-8)

        history["train_loss"].append(total / n_batches)
        history["eval_r2"].append(r2)
        history["s_tag"].append(float(model.s_tag.item()))
        history["s_num"].append(float(model.s_num.item()))

        if verbose and (epoch % max(1, cfg.epochs // 10) == 0
                        or epoch == cfg.epochs - 1):
            print(f"epoch {epoch:3d}  loss={total/n_batches:.4f}  "
                  f"eval R^2={r2:.4f}  s_tag={model.s_tag.item():.2f}  "
                  f"s_num={model.s_num.item():.2f}")
    return model, history, (eval_tokens, eval_values, eval_targets)
