import argparse
from pathlib import Path

import torch
from embedtorch.common.utils.history import plot_history, save_history_csv
from omegaconf import DictConfig
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from data.datamodule import BurntAreasDataModule
from engine.evaluator import Evaluator
from engine.losses import build_criterion
from engine.trainer import Trainer
from models.model import build_model
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.config import load_config
from utils.device import get_device
from utils.logging import setup_logger

CONFIG_PATH = "configs/default.yaml"
CHECKPOINT_DIR = Path("checkpoints")


def build_scheduler(
    cfg: DictConfig, optimizer: torch.optim.Optimizer
) -> torch.optim.lr_scheduler.LRScheduler | ReduceLROnPlateau | None:
    """Build the LR scheduler named by ``cfg.training.scheduler``."""
    name = cfg.training.scheduler
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)
    if name == "plateau":
        # Stepped with validation IoU, so we maximise.
        return ReduceLROnPlateau(optimizer, mode="max")
    if name == "none":
        return None
    raise ValueError(f"unknown scheduler: {cfg.training.scheduler!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the burnt-area segmenter.")
    parser.add_argument(
        "--config", default=CONFIG_PATH, help="Path to the YAML config file."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger()
    torch.manual_seed(cfg.seed)

    device = get_device()
    logger.info(f"Using device: {device}")

    # Data
    datamodule = BurntAreasDataModule(cfg)
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    # Model (from-scratch U-Net by default; pretrained transfer when enabled)
    model = build_model(cfg).to(device)
    if cfg.model.transfer.enabled:
        logger.info(f"Transfer learning from weights: {cfg.model.transfer.weights}")
        if cfg.model.transfer.freeze_encoder and hasattr(model, "encoder"):
            for param in model.encoder.parameters():
                param.requires_grad = False
            logger.info("Encoder frozen.")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = build_scheduler(cfg, optimizer)

    start_epoch = 0
    if cfg.training.resume:
        checkpoint = load_checkpoint(cfg.training.resume, model, optimizer)
        start_epoch = checkpoint.get("epoch", -1) + 1

    criterion = build_criterion(cfg)
    trainer = Trainer(model, optimizer, criterion, device, cfg)
    evaluator = Evaluator(model, criterion, device)

    # Training loop
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_iou": [],
        "val_iou": [],
        "train_dice": [],
        "val_dice": [],
    }
    best_iou = 0.0

    for epoch in range(start_epoch, cfg.training.epochs):
        train_metrics = trainer.train_epoch(train_loader)
        val_metrics = evaluator.evaluate(val_loader)

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_metrics["iou"])
        elif scheduler is not None:
            scheduler.step()

        for key in ("loss", "iou", "dice"):
            history[f"train_{key}"].append(train_metrics[key])
            history[f"val_{key}"].append(val_metrics[key])

        logger.info(
            f"Epoch {epoch:3d}/{cfg.training.epochs} | "
            f"train loss {train_metrics['loss']:.4f} iou {train_metrics['iou']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} iou {val_metrics['iou']:.4f}"
        )

        save_history_csv(history, CHECKPOINT_DIR / "history.csv")
        plot_history(history, CHECKPOINT_DIR, prefix=cfg.name)

        is_best = val_metrics["iou"] > best_iou
        best_iou = max(best_iou, val_metrics["iou"])
        save_checkpoint(
            model,
            optimizer,
            epoch,
            val_metrics["iou"],
            CHECKPOINT_DIR / f"epoch_{epoch:03d}.pt",
            is_best=is_best,
        )

    logger.info(f"Training complete. Best val IoU: {best_iou:.4f}")


if __name__ == "__main__":
    main()
