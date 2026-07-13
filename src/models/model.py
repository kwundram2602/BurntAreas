import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch import Tensor

from models.layers import DoubleConv


class Unet(nn.Module):
    """U-Net with a 4-stage encoder/decoder for binary segmentation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()

        # Encoder
        self.dc1 = DoubleConv(in_channels, 64)
        self.dc2 = DoubleConv(64, 128)
        self.dc3 = DoubleConv(128, 256)
        self.dc4 = DoubleConv(256, 512)
        self.dc5 = DoubleConv(512, 1024)
        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dc_up4 = DoubleConv(1024, 512)
        self.dc_up3 = DoubleConv(512, 256)
        self.dc_up2 = DoubleConv(256, 128)
        self.dc_up1 = DoubleConv(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        # Encoder
        skip_connections = []
        x = self.dc1(x)
        skip_connections.append(x)
        x = self.pool(x)

        x = self.dc2(x)
        skip_connections.append(x)
        x = self.pool(x)

        x = self.dc3(x)
        skip_connections.append(x)
        x = self.pool(x)

        x = self.dc4(x)
        skip_connections.append(x)
        x = self.pool(x)

        x = self.dc5(x)

        # Decoder
        x = self.up4(x)
        x = torch.cat((x, skip_connections[3]), dim=1)
        x = self.dc_up4(x)

        x = self.up3(x)
        x = torch.cat((x, skip_connections[2]), dim=1)
        x = self.dc_up3(x)

        x = self.up2(x)
        x = torch.cat((x, skip_connections[1]), dim=1)
        x = self.dc_up2(x)

        x = self.up1(x)
        x = torch.cat((x, skip_connections[0]), dim=1)
        x = self.dc_up1(x)

        x = self.final_conv(x)
        return x


def build_model(cfg: DictConfig) -> nn.Module:
    """Build the segmentation model from config.

    Returns the from-scratch :class:`Unet` by default. When
    ``cfg.model.transfer.enabled`` is set, returns a ``segmentation_models_pytorch``
    U-Net initialised with TorchGeo pretrained weights (encoder + decoder), with
    the segmentation head re-initialised for the binary task.

    Both models emit logits of shape ``(B, out_channels, H, W)``.

    Note:
        TorchGeo weights fix the encoder and input band count (e.g.
        ``OAM_RGB_RESNET50_TCD`` expects 3-band RGB). ``cfg.data.bands`` and
        ``cfg.model.in_channels`` must match the chosen weights.
    """
    out_channels = cfg.model.out_channels
    if not cfg.model.transfer.enabled:
        return Unet(in_channels=cfg.model.in_channels, out_channels=out_channels)

    # Imported lazily: the transfer path pulls in smp/timm and downloads weights.
    from torchgeo.models import Unet_Weights, unet

    weights = Unet_Weights[cfg.model.transfer.weights]
    return unet(weights=weights, classes=out_channels)
