from collections.abc import Callable
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from omegaconf import DictConfig


class Trainer:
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

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        # tqdm wraps the DataLoader - shows a per-batch progress bar in the terminal.
        # set_postfix() updates the live stats shown at the end of the bar.
        loop = tqdm(loader, desc="Train", leave=False)
        for x, y in loop:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            loss = self.criterion(self.model(x), y)
            loss.backward()
            if self.cfg.training.gradient_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.gradient_clip)
            self.optimizer.step()
            total_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / len(loader)

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        for x, y in tqdm(loader, desc="Val", leave=False):
            x, y = x.to(self.device), y.to(self.device)
            total_loss += self.criterion(self.model(x), y).item()
        return total_loss / len(loader)
