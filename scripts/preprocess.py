import re
from pathlib import Path

from embedtorch.segmentation.data import save_split, split_dataset

DATA_ROOT = Path(r"D:\EAGLE\SoSe2026\BurntAreas\datafiles")


def normalize_underscores(directory: Path) -> int:
    """
    Rename files, so that labels and images share the same stem.
    """
    renamed = 0
    for file_path in list(directory.iterdir()):
        if not file_path.is_file():
            continue
        normalized_name = re.sub(r"_+", "_", file_path.name)
        if normalized_name == file_path.name:
            continue
        target = file_path.with_name(normalized_name)
        if target.exists():
            raise FileExistsError(f"normalized name already exists: {target}")
        file_path.rename(target)
        renamed += 1
    return renamed


def main() -> None:
    images_renamed = normalize_underscores(DATA_ROOT / "images")
    labels_renamed = normalize_underscores(DATA_ROOT / "labels")
    print(f"renamed {images_renamed} image files, {labels_renamed} label files")

    split = split_dataset(DATA_ROOT)
    print(
        f"pairs -> train={len(split.train)} "
        f"val={len(split.val)} test={len(split.test)}"
    )

    out_path = save_split(split, overwrite=True)
    print(f"wrote split to {out_path}")


if __name__ == "__main__":
    main()
