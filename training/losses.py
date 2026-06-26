from torch import Tensor


def dice_loss(preds: Tensor, targets: Tensor) -> Tensor:
    raise NotImplementedError


def cross_entropy_loss(preds: Tensor, targets: Tensor) -> Tensor:
    raise NotImplementedError
