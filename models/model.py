import torch.nn as nn
from torch import Tensor


class SegmentationModel(nn.Module):
    def __init__(self, num_classes: int, encoder: str = "resnet50") -> None:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        # Returns BxCxHxW
        raise NotImplementedError
