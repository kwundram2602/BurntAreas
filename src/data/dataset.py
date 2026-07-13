from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from embedtorch.segmentation.data import load_split
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import tv_tensors

from utils.geo import read_raster

VALID_SPLITS = ("train", "val", "test")


def load_image(path: Path, bands: list[int] | None) -> Tensor:
    """Read an image raster as a float32 tensor in ``[0, 1]``.

    Non-finite pixels (NaN/inf nodata, common in multispectral tiles) are zeroed
    before per-image min-max scaling, otherwise a single NaN would propagate
    through ``min``/``max`` and poison the whole tensor (and the training loss).
    """
    arr = read_raster(path, bands)  # (C, H, W) float32
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = arr.min(), arr.max()
    arr = (arr - lo) / (hi - lo + 1e-8)
    return torch.from_numpy(arr)


class BurntAreasDataset(Dataset):
    """Image/mask pairs for one split, read from a split JSON index.

    The split JSON is written by ``embedtorch.segmentation.data.save_split`` (see
    ``scripts/preprocess.py``). Each sample is a ``(image, mask)`` pair where the
    image is a float32 tensor in ``[0, 1]`` of shape ``(C, H, W)`` and the mask is
    a binary float32 tensor of shape ``(1, H, W)`` with values in ``{0, 1}``.
    """

    def __init__(
        self,
        root: Path,
        split_path: Path,
        split_id: str,
        transform: Callable | None = None,
        bands: list[int] | None = None,
    ) -> None:
        """Build the dataset for a single split.

        Args:
            root: Data root resolved to ``<root>/images`` and ``<root>/labels``.
            split_path: Path to the split JSON index file.
            split_id: Which split to load: ``"train"``, ``"val"`` or ``"test"``.
            transform: Optional torchvision-v2 transform applied jointly to
                ``(image, mask)``. The image is wrapped as a ``tv_tensors.Image``
                and the mask as a ``tv_tensors.Mask`` so geometric ops stay in sync
                and normalisation skips the mask.
            bands: 1-indexed image bands to read; ``None`` reads all bands.

        Raises:
            ValueError: If ``split_id`` is not one of ``VALID_SPLITS``.
        """
        if split_id not in VALID_SPLITS:
            raise ValueError(
                f"split_id must be one of {VALID_SPLITS}, got {split_id!r}"
            )

        split = load_split(split_path, data_path=root)
        self.pairs = getattr(split, split_id)
        self.transform = transform
        self.bands = bands

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        # Returns (image, mask)
        image_path, label_path = self.pairs[idx]

        image = load_image(image_path, self.bands)  # (C, H, W) float [0, 1]

        mask_arr = read_raster(label_path, bands=[1])  # (1, H, W) float32
        mask = torch.from_numpy((mask_arr > 0).astype(np.float32))  # binarise -> {0, 1}

        if self.transform is not None:
            image = tv_tensors.Image(image)
            mask = tv_tensors.Mask(mask)
            image, mask = self.transform(image, mask)

        return image, mask
