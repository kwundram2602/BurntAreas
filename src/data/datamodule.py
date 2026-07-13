"""Ties the datasets and their data loaders together."""

from pathlib import Path

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from data.dataset import BurntAreasDataset
from data.transforms import get_train_transforms, get_val_transforms


class BurntAreasDataModule:
    """Builds the train/val datasets and their loaders from a config."""

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.root = Path(cfg.data.root)
        self.split_path = self.root / "split" / "split.json"
        self.bands = (
            list(cfg.geo.bands) if "geo" in cfg and "bands" in cfg.geo else None
        )
        # pin_memory only helps CUDA transfers; enabling it on CPU just warns.
        self.pin_memory = torch.cuda.is_available()

    def train_dataloader(self) -> DataLoader:
        dataset = BurntAreasDataset(
            self.root,
            self.split_path,
            "train",
            transform=get_train_transforms(self.cfg.data.image_size),
            bands=self.bands,
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg.data.batch_size,
            shuffle=True,
            num_workers=self.cfg.data.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        return self._eval_dataloader("val")

    def test_dataloader(self) -> DataLoader:
        return self._eval_dataloader("test")

    def _eval_dataloader(self, split_id: str) -> DataLoader:
        dataset = BurntAreasDataset(
            self.root,
            self.split_path,
            split_id,
            transform=get_val_transforms(self.cfg.data.image_size),
            bands=self.bands,
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg.data.batch_size,
            shuffle=False,
            num_workers=self.cfg.data.num_workers,
            pin_memory=self.pin_memory,
        )
