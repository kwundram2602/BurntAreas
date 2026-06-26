from pathlib import Path
from torch import Tensor
from torch.utils.data import Dataset


class BurntAreasDataset(Dataset):
    def __init__(self, root: Path, split: str, transform=None) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        # Returns (image, mask)
        raise NotImplementedError
