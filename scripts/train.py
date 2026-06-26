from pathlib import Path
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

from data.dataset import SegmentationDataset
from data.transforms import get_train_transforms, get_val_transforms
from models.model import SegmentationModel
from training.trainer import Trainer
from training.losses import cross_entropy_loss
from utils.device import get_device
from utils.checkpoint import save_checkpoint
from utils.logging import setup_logger, init_wandb
from utils.viz import plot_training_curves


def main() -> None:
    cfg = OmegaConf.load("configs/experiment.yaml")
    logger = setup_logger()
    torch.manual_seed(cfg.seed)

    device = get_device()

    if cfg.logging.use_wandb:
        init_wandb(cfg)

    # Data
    train_ds = SegmentationDataset(
        Path(cfg.data.root),
        split="train",
        transform=get_train_transforms(cfg.data.image_size),
    )
    val_ds = SegmentationDataset(
        Path(cfg.data.root),
        split="val",
        transform=get_val_transforms(cfg.data.image_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )

    # Model
    encoder = cfg.model.get("encoder", "resnet50")
    model = SegmentationModel(cfg.model.num_classes, encoder=encoder)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    criterion = cross_entropy_loss
    trainer = Trainer(model, optimizer, criterion, device, cfg)

    # Training loop
    train_losses, val_losses = [], []
    best_val = float("inf")

    for epoch in range(cfg.training.epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_loss = trainer.eval_epoch(val_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        logger.info(
            f"Epoch {epoch:3d}/{cfg.training.epochs} | train {train_loss:.4f} | val {val_loss:.4f}"
        )

        if cfg.logging.use_wandb:
            import wandb

            wandb.log({"train/loss": train_loss, "val/loss": val_loss, "epoch": epoch})

        is_best = val_loss < best_val
        best_val = min(best_val, val_loss)
        save_checkpoint(
            model,
            optimizer,
            epoch,
            val_loss,
            f"checkpoints/epoch_{epoch:03d}.pt",
            is_best=is_best,
        )

    plot_training_curves(train_losses, val_losses)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
