"""Load experiment configuration from YAML."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path) -> DictConfig:
    """Load a YAML config file into an OmegaConf ``DictConfig``.

    Args:
        path: Path to the YAML config file.

    Returns:
        The parsed config as a ``DictConfig``.

    Raises:
        TypeError: If the YAML top level is not a mapping.
    """
    cfg = OmegaConf.load(Path(path))
    if not isinstance(cfg, DictConfig):
        raise TypeError(
            f"expected a mapping at the top level of {path}, got {type(cfg).__name__}"
        )
    return cfg
