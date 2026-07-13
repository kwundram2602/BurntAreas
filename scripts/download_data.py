"""Download the Kaggle wildfire burned-area dataset into ``datafiles/``.

Reproduces the layout the project expects::

    datafiles/
    ├── images/   # 517 multispectral .tif tiles
    └── labels/   # 517 matching binary-mask .tif tiles
Usage::
    uv run scripts/download_data.py

Requires Kaggle API credentials
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kaggle.api.kaggle_api_extended import KaggleApi

DATASET_SLUG = "bingolo/wildfire-burned-area-segmentation-dataset"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
IMAGES_DEST = PROJECT_ROOT / "datafiles" / "images"
LABELS_DEST = PROJECT_ROOT / "datafiles" / "labels"

# Source folders are matched by substring (case-insensitive) so we are robust to
# the dataset using "images"/"masks" or "images"/"labels".
IMAGE_DIR_HINTS = ("image",)
LABEL_DIR_HINTS = ("mask", "label")

TIF_SUFFIXES = {".tif", ".tiff"}

CREDENTIALS_HELP = (
    "Kaggle API credentials not found.\n"
    "  1. Open https://www.kaggle.com/settings and click 'Create New Token'.\n"
    f"  2. Save the downloaded kaggle.json to: {Path.home() / '.kaggle' / 'kaggle.json'}\n"
    "     (or set the KAGGLE_USERNAME and KAGGLE_KEY environment variables).\n"
    "See https://www.kaggle.com/docs/api#authentication"
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("download_data")


def _authenticated_api() -> KaggleApi:
    """Return an authenticated Kaggle API client, or exit with setup guidance."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:
        raise SystemExit("The 'kaggle' package is not installed. Run: uv add kaggle") from e
    except (OSError, ValueError) as e:
        # Some kaggle versions authenticate during import.
        raise SystemExit(CREDENTIALS_HELP) from e

    api = KaggleApi()
    try:
        api.authenticate()
    except (OSError, ValueError) as e:
        raise SystemExit(CREDENTIALS_HELP) from e
    return api


def download_dataset(dest: Path) -> None:
    """Download and unzip the Kaggle dataset into ``dest``."""
    api = _authenticated_api()
    dest.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", DATASET_SLUG, dest)
    api.dataset_download_files(DATASET_SLUG, path=str(dest), unzip=True, quiet=False)


def iter_tifs(directory: Path) -> list[Path]:
    """Return the .tif/.tiff files directly inside ``directory``, name-sorted."""
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in TIF_SUFFIXES)


def find_tif_dir(root: Path, hints: tuple[str, ...]) -> Path:
    """Find the directory under ``root`` matching a hint and holding the most .tif files."""
    candidates = [
        directory
        for directory in root.rglob("*")
        if directory.is_dir()
        and any(hint in directory.name.lower() for hint in hints)
        and iter_tifs(directory)
    ]
    if not candidates:
        found = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_dir())
        raise SystemExit(
            f"No {hints} directory with .tif files found under {root}.\n"
            f"Directories present: {found}"
        )
    return max(candidates, key=lambda directory: len(iter_tifs(directory)))


def copy_tifs(src: Path, dest: Path) -> int:
    """Copy every .tif/.tiff file from ``src`` into ``dest``; return how many."""
    dest.mkdir(parents=True, exist_ok=True)
    tifs = iter_tifs(src)
    for tif in tifs:
        shutil.copy2(tif, dest / tif.name)
    return len(tifs)


def main() -> None:
    if any(RAW_DIR.rglob("*.tif")):
        log.info("Raw data already present in %s, skipping download.", RAW_DIR)
    else:
        download_dataset(RAW_DIR)

    images_src = find_tif_dir(RAW_DIR, IMAGE_DIR_HINTS)
    labels_src = find_tif_dir(RAW_DIR, LABEL_DIR_HINTS)
    log.info("Source images: %s", images_src.relative_to(RAW_DIR))
    log.info("Source labels: %s", labels_src.relative_to(RAW_DIR))

    n_images = copy_tifs(images_src, IMAGES_DEST)
    n_labels = copy_tifs(labels_src, LABELS_DEST)
    log.info("Copied %d images -> %s", n_images, IMAGES_DEST)
    log.info("Copied %d labels -> %s", n_labels, LABELS_DEST)

    if n_images != n_labels:
        log.warning("Image/label count mismatch: %d images vs %d labels", n_images, n_labels)
    log.info("Done.")


if __name__ == "__main__":
    main()
