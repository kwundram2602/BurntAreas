from collections.abc import Callable

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.metrics import dice_score, iou_score


class Trainer:
    """Runs one training epoch: optimisation plus loss/IoU/Dice tracking."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        device: torch.device,
        cfg: DictConfig,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.cfg = cfg

        # Mixed precision only helps (and is only supported) on CUDA.
        self.use_amp = cfg.training.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
        """Train for one epoch and return mean ``loss``/``iou``/``dice``."""
        self.model.train()
        total_loss, total_iou, total_dice = 0.0, 0.0, 0.0

        # tqdm wraps the DataLoader - shows a per-batch progress bar in the terminal.
        # set_postfix() updates the live stats shown at the end of the bar.
        loop = tqdm(loader, desc="Train", leave=False)
        for x, y in loop:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            if self.cfg.training.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.training.gradient_clip
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            total_iou += iou_score(logits, y)
            total_dice += dice_score(logits, y)
            loop.set_postfix(loss=f"{loss.item():.4f}")

        n = len(loader)
        return {
            "loss": total_loss / n,
            "iou": total_iou / n,
            "dice": total_dice / n,
        }
