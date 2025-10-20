from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, 0, 0.01)
        nn.init.zeros_(module.bias)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_batchnorm: bool = True) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm),
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        )
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)
        self.block.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class MultiTaskUNet(nn.Module):
    """
    ResNet34-based U-Net with multiple output heads:
    - Segmentation logits (C classes)
    - Restoration image (R channels, typically 3 per target)
    - Regression vector (K scalars)
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 6,
        regression_channels: int = 0,
        restoration_channels: int = 0,
        encoder_name: str = "resnet34",
        encoder_pretrained: bool = True,
        decoder_base_channels: int = 256,
    ) -> None:
        super().__init__()
        if encoder_name != "resnet34":
            raise ValueError("Currently only resnet34 encoder is supported.")
        weights = None
        if encoder_pretrained:
            try:
                weights = models.ResNet34_Weights.IMAGENET1K_V1
            except AttributeError:  # torchvision < 0.13 compatibility
                weights = "IMAGENET1K_V1"
        base_model = models.resnet34(weights=weights)

        if in_channels != 3:
            conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                if encoder_pretrained and base_model.conv1.weight.shape[1] == 3:
                    conv1.weight[:, :3, :, :] = base_model.conv1.weight
                    if in_channels > 3:
                        nn.init.kaiming_normal_(conv1.weight[:, 3:, :, :], mode="fan_out", nonlinearity="relu")
            base_model.conv1 = conv1

        self.encoder = base_model
        self.encoder_layers = nn.ModuleList(
            [
                nn.Sequential(self.encoder.conv1, self.encoder.bn1, self.encoder.relu),
                nn.Sequential(self.encoder.maxpool, self.encoder.layer1),
                self.encoder.layer2,
                self.encoder.layer3,
                self.encoder.layer4,
            ]
        )

        encoder_channels = [64, 64, 128, 256, 512]
        self.center = ConvBlock(encoder_channels[-1], decoder_base_channels)

        decoder_channels = [
            decoder_base_channels,
            decoder_base_channels // 2,
            decoder_base_channels // 2,
            decoder_base_channels // 4,
        ]

        self.decoder_blocks = nn.ModuleList(
            [
                DecoderBlock(decoder_channels[0], encoder_channels[-2], decoder_channels[1]),
                DecoderBlock(decoder_channels[1], encoder_channels[-3], decoder_channels[2]),
                DecoderBlock(decoder_channels[2], encoder_channels[-4], decoder_channels[3]),
                DecoderBlock(decoder_channels[3], encoder_channels[-5], decoder_channels[3]),
            ]
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(decoder_channels[3], decoder_channels[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_channels[3]),
            nn.ReLU(inplace=True),
        )

        self.segmentation_head: Optional[nn.Module] = None
        self.restoration_head: Optional[nn.Module] = None
        self.regression_head: Optional[nn.Module] = None

        if num_classes > 0:
            self.segmentation_head = nn.Conv2d(decoder_channels[3], num_classes, kernel_size=1)
            nn.init.xavier_uniform_(self.segmentation_head.weight)
            if self.segmentation_head.bias is not None:
                nn.init.zeros_(self.segmentation_head.bias)

        if restoration_channels > 0:
            self.restoration_head = nn.Sequential(
                nn.Conv2d(decoder_channels[3], restoration_channels, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )
            self.restoration_head.apply(_init_weights)

        if regression_channels > 0:
            self.regression_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(decoder_channels[3], decoder_channels[3] // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(decoder_channels[3] // 2, regression_channels),
            )
            self.regression_head.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        encoder_features = []
        out = x
        for layer in self.encoder_layers:
            out = layer(out)
            encoder_features.append(out)

        bottleneck = self.center(encoder_features[-1])

        dec = bottleneck
        skip_features = encoder_features[:-1][::-1]
        for idx, decoder_block in enumerate(self.decoder_blocks):
            skip = skip_features[idx] if idx < len(skip_features) else skip_features[-1]
            dec = decoder_block(dec, skip)

        features = self.final_conv(dec)

        outputs: Dict[str, torch.Tensor] = {}

        if self.segmentation_head is not None:
            seg_logits = self.segmentation_head(features)
            seg_logits = F.interpolate(seg_logits, size=x.shape[2:], mode="bilinear", align_corners=False)
            outputs["segmentation"] = seg_logits

        if self.restoration_head is not None:
            rest = self.restoration_head(features)
            rest = F.interpolate(rest, size=x.shape[2:], mode="bilinear", align_corners=False)
            outputs["restoration"] = rest

        if self.regression_head is not None:
            outputs["regression"] = self.regression_head(features)

        outputs["features"] = features
        return outputs
