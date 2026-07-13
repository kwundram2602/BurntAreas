"""Loss functions for binary segmentation.

Models emit raw logits of shape ``(B, 1, H, W)`` and targets are float masks of
the same shape with values in ``{0, 1}``. All losses here operate on logits and
apply ``sigmoid`` internally.
"""

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch import Tensor


class DiceLoss(nn.Module):
    """Soft Dice loss for binary masks.

    ``1 - Dice`` over the sigmoid of the logits, averaged across the batch.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        preds = torch.sigmoid(logits)
        intersection = (preds * targets).sum(dim=(2, 3))
        union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Weighted sum of ``BCEWithLogitsLoss`` and :class:`DiceLoss`.

    BCE drives pixel-wise correctness while Dice counters the foreground/
    background imbalance typical of burned-area masks.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: float | None = None,
    ) -> None:
        super().__init__()
        weight = torch.tensor(pos_weight) if pos_weight is not None else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=weight)
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        bce = self.bce(logits, targets)
        dice = self.dice(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice


def build_criterion(cfg: DictConfig) -> nn.Module:
    """Build the training criterion from config.

    Reads an optional ``training.pos_weight`` for class imbalance; defaults to a
    balanced :class:`BCEDiceLoss`.
    """
    pos_weight = cfg.training.get("pos_weight") if "training" in cfg else None
    return BCEDiceLoss(pos_weight=pos_weight)
