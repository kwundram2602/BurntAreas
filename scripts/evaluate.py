from pathlib import Path
from omegaconf import OmegaConf

from data.dataset import SegmentationDataset
from data.transforms import get_val_transforms
from models.model import SegmentationModel
from utils.device import get_device
from utils.checkpoint import load_checkpoint


def main() -> None:
    cfg = OmegaConf.load("configs/experiment.yaml")
    device = get_device()

    encoder = cfg.model.get("encoder", "resnet50")
    model = SegmentationModel(cfg.model.num_classes, encoder=encoder)
    load_checkpoint("checkpoints/best.pt", model)
    model = model.to(device).eval()

    # TODO: load your evaluation dataset here
    # dataset = SegmentationDataset(
    #     Path(cfg.data.root),
    #     split="test",
    #     transform=get_val_transforms(cfg.data.image_size),
    # )
    # loader = DataLoader(dataset, batch_size=cfg.data.batch_size)

    print("Evaluation complete.")


if __name__ == "__main__":
    main()
