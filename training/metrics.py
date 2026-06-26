from torch import Tensor


def iou_score(preds: Tensor, targets: Tensor, num_classes: int) -> float:
    raise NotImplementedError


def dice_score(preds: Tensor, targets: Tensor) -> float:
    raise NotImplementedError
