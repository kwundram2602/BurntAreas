"""Binary segmentation metrics.

All functions take raw logits of shape ``(B, 1, H, W)`` and float targets in
``{0, 1}`` of the same shape. Logits are thresholded at ``sigmoid > threshold``;
scores are computed per sample and averaged across the batch.
"""

import torch
from torch import Tensor

DEFAULT_THRESHOLD = 0.5
_EPS = 1e-7


def _binarize(logits: Tensor, threshold: float) -> Tensor:
    return (torch.sigmoid(logits) > threshold).float()


@torch.no_grad()
def iou_score(
    logits: Tensor, targets: Tensor, threshold: float = DEFAULT_THRESHOLD
) -> float:
    """Mean intersection-over-union (Jaccard) over the batch."""
    preds = _binarize(logits, threshold)
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - intersection
    iou = (intersection + _EPS) / (union + _EPS)
    return iou.mean().item()


@torch.no_grad()
def dice_score(
    logits: Tensor, targets: Tensor, threshold: float = DEFAULT_THRESHOLD
) -> float:
    """Mean Dice (F1) coefficient over the batch."""
    preds = _binarize(logits, threshold)
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    denom = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + _EPS) / (denom + _EPS)
    return dice.mean().item()
