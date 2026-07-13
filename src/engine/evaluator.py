from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.metrics import dice_score, iou_score


class Evaluator:
    """Runs validation over a data loader: average loss and metrics."""

    def __init__(
        self,
        model: nn.Module,
        criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        device: torch.device,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.device = device

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """Return mean ``loss``/``iou``/``dice`` over ``loader``."""
        self.model.eval()
        total_loss, total_iou, total_dice = 0.0, 0.0, 0.0
        for x, y in tqdm(loader, desc="Val", leave=False):
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            total_loss += self.criterion(logits, y).item()
            total_iou += iou_score(logits, y)
            total_dice += dice_score(logits, y)

        n = len(loader)
        return {
            "loss": total_loss / n,
            "iou": total_iou / n,
            "dice": total_dice / n,
        }
