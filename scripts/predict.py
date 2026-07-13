"""Run inference with a trained model on the held-out test split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from data.datamodule import BurntAreasDataModule
from engine.evaluator import Evaluator
from engine.losses import build_criterion
from models.model import build_model
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.device import get_device
from utils.logging import setup_logger

CONFIG_PATH = "configs/default.yaml"
CHECKPOINT_PATH = "checkpoints/best.pt"
PREDICTION_PATH = Path("checkpoints/predictions.png")
N_PREVIEW = 4
MASK_THRESHOLD = 0.5


@torch.no_grad()
def save_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    out_path: Path,
    n: int = N_PREVIEW,
) -> None:
    """Save an image | ground-truth | prediction grid for the first ``n`` samples."""
    model.eval()
    images, masks = next(iter(loader))
    logits = model(images.to(device))
    preds = (torch.sigmoid(logits) > MASK_THRESHOLD).float().cpu()

    n = min(n, images.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for row in range(n):
        rgb = images[row, :3].permute(1, 2, 0)
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
        axes[row][0].imshow(rgb.numpy())
        axes[row][1].imshow(masks[row, 0].numpy(), cmap="gray")
        axes[row][2].imshow(preds[row, 0].numpy(), cmap="gray")
    for ax, title in zip(axes[0], ("image", "ground truth", "prediction")):
        ax.set_title(title)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on the test split.")
    parser.add_argument(
        "--config", default=CONFIG_PATH, help="Path to the YAML config file."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger()
    device = get_device()

    model = build_model(cfg).to(device)
    load_checkpoint(CHECKPOINT_PATH, model)
    model.eval()

    test_loader = BurntAreasDataModule(cfg).test_dataloader()

    evaluator = Evaluator(model, build_criterion(cfg), device)
    metrics = evaluator.evaluate(test_loader)
    logger.info(
        f"Test | loss {metrics['loss']:.4f} | "
        f"iou {metrics['iou']:.4f} | dice {metrics['dice']:.4f}"
    )

    save_predictions(model, test_loader, device, PREDICTION_PATH)
    logger.info(f"Saved prediction preview -> {PREDICTION_PATH}")


if __name__ == "__main__":
    main()
