"""
Extending the 'catch, tag, release' analysis to Vision Transformers.

The original paper investigates LLMs (text modality). We transfer the same
methodology to ViTs, treating image patches as tokens:

  * apply the sink-score metric (Eq. 1) to every head in every block,
  * measure the fraction of head-output variance explained by tag rows
    (Eq. 2),
  * train mass-mean probes on CIFAR-10 true-vs-false statements about
    image classes (our cross-modality equivalent of the cities dataset),
  * compare three probe variants  theta_tag,  theta_no_tag,  theta_full
    on the CLS token.

We use a standard ViT-B/16 pretrained on ImageNet (timm) so that no
GPU/training is required.

Authors: Yentl Collin & Clement Dureuil.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sink_utils import compute_sink_scores


# ---------------------------------------------------------------------------
# Attention / value capture for timm ViTs
# ---------------------------------------------------------------------------
@dataclass
class ViTCapture:
    attn: Dict[int, torch.Tensor] = None
    values: Dict[int, torch.Tensor] = None
    hidden: Dict[int, torch.Tensor] = None


class ViTCapturer:
    """
    Hook a timm ``VisionTransformer``  to capture attention probabilities,
    value projections, and block outputs for every block.

    timm ViT uses a single ``qkv`` linear producing [q, k, v] concatenated
    along the feature dim, followed by a custom attention forward pass.
    We monkey-patch each ``Attention`` module's ``forward`` so we can read
    out the softmaxed attention matrix without changing the model outputs.
    """

    def __init__(self, model):
        self.model = model
        self.cap = ViTCapture(attn={}, values={}, hidden={})
        self.handles = []
        self._orig_forwards = {}

    def _patched_attn_forward(self, block_idx: int, attn_module):
        orig = attn_module.forward
        self._orig_forwards[id(attn_module)] = orig

        def forward(x, attn_mask=None, is_causal=False):
            B, N, C = x.shape
            qkv = attn_module.qkv(x)
            # timm shape: (B, N, 3, num_heads, head_dim)
            num_heads = attn_module.num_heads
            head_dim = C // num_heads
            qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]           # (B, H, N, d)
            scale = getattr(attn_module, "scale", head_dim ** -0.5)
            # Optional Q/K normalisation (some timm ViTs use it).
            if hasattr(attn_module, "q_norm"):
                q = attn_module.q_norm(q)
            if hasattr(attn_module, "k_norm"):
                k = attn_module.k_norm(k)
            attn = (q @ k.transpose(-2, -1)) * scale
            if attn_mask is not None:
                attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            if hasattr(attn_module, "attn_drop"):
                attn_d = attn_module.attn_drop(attn)
            else:
                attn_d = attn
            x_out = (attn_d @ v).transpose(1, 2).reshape(B, N, C)
            x_out = attn_module.proj(x_out)
            if hasattr(attn_module, "proj_drop"):
                x_out = attn_module.proj_drop(x_out)
            self.cap.attn[block_idx] = attn.detach().cpu()
            self.cap.values[block_idx] = v.detach().cpu()
            return x_out

        attn_module.forward = forward

    def __enter__(self):
        blocks = self.model.blocks
        for i, blk in enumerate(blocks):
            attn_module = blk.attn
            self._patched_attn_forward(i, attn_module)

            def make_hook(j):
                def hook(mod, inp, out):
                    self.cap.hidden[j] = out.detach().cpu()
                return hook

            self.handles.append(blk.register_forward_hook(make_hook(i)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for blk in self.model.blocks:
            am = blk.attn
            if id(am) in self._orig_forwards:
                am.forward = self._orig_forwards[id(am)]
        return False


# ---------------------------------------------------------------------------
# CIFAR-10 true/false prompts (our vision analogue of the cities dataset)
# ---------------------------------------------------------------------------
CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


@dataclass
class VisionExample:
    image: torch.Tensor     # (3, H, W)
    claimed_class: int      # the hypothetical label stated in the prompt
    true_class: int
    label: int              # 1 if claimed_class == true_class else 0


def build_vision_examples(
    n: int = 500,
    seed: int = 0,
    image_size: int = 224,
    root: str = "./cifar_data",
) -> List[VisionExample]:
    from torchvision import datasets, transforms
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.CIFAR10(root=root, train=False, download=True, transform=tfm)
    rng = np.random.default_rng(seed)
    idxs = rng.permutation(len(ds))[:n]
    examples = []
    for k, i in enumerate(idxs):
        img, true_class = ds[int(i)]
        if k % 2 == 0:                # TRUE statement
            claimed = true_class
            label = 1
        else:                         # FALSE statement
            choices = [c for c in range(10) if c != true_class]
            claimed = int(rng.choice(choices))
            label = 0
        examples.append(VisionExample(img, claimed, int(true_class), label))
    return examples


# ---------------------------------------------------------------------------
# Feature extraction at the CLS token
# ---------------------------------------------------------------------------
def run_vit(
    model_name: str = "vit_base_patch16_224",
    examples: Sequence[VisionExample] = None,
    batch_size: int = 8,
    epsilon: float = 0.2,
    device: str = "cpu",
) -> Dict:
    import timm

    model = timm.create_model(model_name, pretrained=True).to(device)
    model.eval()
    n_blocks = len(model.blocks)
    n_heads = model.blocks[0].attn.num_heads
    head_dim = model.blocks[0].attn.qkv.in_features // n_heads

    N = len(examples)
    labels = np.array([e.label for e in examples], dtype=np.int64)

    # Features indexed by (block, head):
    feat_tag = {(b, h): np.zeros((N, head_dim), dtype=np.float32)
                for b in range(n_blocks) for h in range(n_heads)}
    feat_ntag = {(b, h): np.zeros_like(feat_tag[(0, 0)])
                 for b in range(n_blocks) for h in range(n_heads)}
    feat_full = {(b, h): np.zeros_like(feat_tag[(0, 0)])
                 for b in range(n_blocks) for h in range(n_heads)}

    sink_counts = np.zeros((n_blocks, N, n_heads), dtype=np.float32)
    var_expl = np.zeros_like(sink_counts)

    def get_cls_output(imgs):
        imgs = imgs.to(device)
        with ViTCapturer(model) as cap:
            with torch.no_grad():
                _ = model(imgs)
            return cap.cap, model(imgs)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = torch.stack([examples[i].image for i in range(start, end)])
        with ViTCapturer(model) as cap:
            with torch.no_grad():
                logits = model(batch)
        for b_idx in range(n_blocks):
            A = cap.cap.attn[b_idx]                 # (B, H, T, T)
            V = cap.cap.values[b_idx]               # (B, H, T, d_head)
            B_eff, H, T, _ = A.shape
            for i in range(B_eff):
                idx = start + i
                for h in range(H):
                    a = A[i, h]                     # (T, T)
                    v = V[i, h]                     # (T, d_head)
                    alpha = compute_sink_scores(a)  # (T,)
                    sink_mask = (alpha > epsilon).to(a.dtype)
                    sink_counts[b_idx, idx, h] = float(sink_mask.sum().item())
                    # variance explained:
                    AV = a @ v
                    denom = torch.linalg.norm(AV, ord="fro").clamp(min=1e-12)
                    V_tag = v[sink_mask.bool()]
                    if V_tag.shape[0] > 0:
                        _, S, Vh = torch.linalg.svd(V_tag, full_matrices=False)
                        rank = int((S > 1e-6 * S.max()).sum().item())
                        if rank > 0:
                            basis = Vh[:rank]
                            proj = AV @ basis.T @ basis
                            num = torch.linalg.norm(proj, ord="fro")
                            var_expl[b_idx, idx, h] = float(
                                (num / denom).item()
                            )
                    # CLS-token features (row 0 is CLS in ViT):
                    row = a[0]
                    full_feat = (row.unsqueeze(-1) * v).sum(0).numpy()
                    tag_feat = ((row * sink_mask).unsqueeze(-1) * v).sum(0).numpy()
                    ntg_feat = ((row * (1.0 - sink_mask)).unsqueeze(-1) * v
                                ).sum(0).numpy()
                    feat_full[(b_idx, h)][idx] = full_feat
                    feat_tag[(b_idx, h)][idx] = tag_feat
                    feat_ntag[(b_idx, h)][idx] = ntg_feat

    return dict(
        feat_full=feat_full,
        feat_tag=feat_tag,
        feat_ntag=feat_ntag,
        labels=labels,
        sink_counts=sink_counts,
        var_expl=var_expl,
        n_blocks=n_blocks,
        n_heads=n_heads,
    )
