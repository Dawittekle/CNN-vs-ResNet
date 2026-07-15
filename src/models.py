from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class OptionAShortcut(nn.Module):
    """Parameter-free CIFAR ResNet shortcut from the original paper."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        if out_channels < in_channels:
            raise ValueError("Option A shortcut cannot reduce channels.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride > 1:
            x = x[:, :, :: self.stride, :: self.stride]
        channel_gap = self.out_channels - self.in_channels
        if channel_gap == 0:
            return x
        left = channel_gap // 2
        right = channel_gap - left
        return F.pad(x, (0, 0, 0, 0, left, right), "constant", 0.0)


class ProjectionShortcut(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )


class PlainBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            conv3x3(in_channels, out_channels, stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            conv3x3(out_channels, out_channels),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BasicResidualBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        shortcut: Literal["A", "B"] = "A",
    ) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride == 1 and in_channels == out_channels:
            self.shortcut: nn.Module = nn.Identity()
        elif shortcut == "A":
            self.shortcut = OptionAShortcut(in_channels, out_channels, stride)
        elif shortcut == "B":
            self.shortcut = ProjectionShortcut(in_channels, out_channels, stride)
        else:
            raise ValueError("shortcut must be 'A' or 'B'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))
        out = residual + self.shortcut(x)
        return self.relu(out)


class CIFARClassifier(nn.Module):
    def __init__(
        self,
        block: type[nn.Module],
        blocks_per_stage: int = 3,
        base_channels: int = 16,
        num_classes: int = 10,
        shortcut: Literal["A", "B"] = "A",
    ) -> None:
        super().__init__()
        self.in_channels = base_channels
        self.stem = nn.Sequential(
            conv3x3(3, base_channels),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(block, base_channels, blocks_per_stage, stride=1, shortcut=shortcut)
        self.stage2 = self._make_stage(block, base_channels * 2, blocks_per_stage, stride=2, shortcut=shortcut)
        self.stage3 = self._make_stage(block, base_channels * 4, blocks_per_stage, stride=2, shortcut=shortcut)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(base_channels * 4, num_classes)
        self._initialize()

    def _make_stage(
        self,
        block: type[nn.Module],
        out_channels: int,
        blocks: int,
        stride: int,
        shortcut: Literal["A", "B"],
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        for block_index in range(blocks):
            block_stride = stride if block_index == 0 else 1
            if block is BasicResidualBlock:
                layers.append(block(self.in_channels, out_channels, block_stride, shortcut=shortcut))
            else:
                layers.append(block(self.in_channels, out_channels, block_stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    block: type[nn.Module]


MODEL_SPECS = {
    "plain": ModelSpec("plain", "Plain CIFAR CNN-20 without shortcut connections", PlainBlock),
    "residual": ModelSpec("residual", "CIFAR ResNet-20 with hand-written residual blocks", BasicResidualBlock),
}


def build_model(
    name: Literal["plain", "residual"],
    blocks_per_stage: int = 3,
    base_channels: int = 16,
    num_classes: int = 10,
    shortcut: Literal["A", "B"] = "A",
) -> CIFARClassifier:
    if name not in MODEL_SPECS:
        raise KeyError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_SPECS)}")
    return CIFARClassifier(
        block=MODEL_SPECS[name].block,
        blocks_per_stage=blocks_per_stage,
        base_channels=base_channels,
        num_classes=num_classes,
        shortcut=shortcut,
    )


def shape_trace(model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 32, 32)) -> list[tuple[str, tuple[int, ...]]]:
    trace: list[tuple[str, tuple[int, ...]]] = []

    def hook(name: str):
        def _hook(_: nn.Module, __: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            trace.append((name, tuple(output.shape)))

        return _hook

    handles = []
    for name, module in model.named_children():
        handles.append(module.register_forward_hook(hook(name)))
    model.eval()
    with torch.no_grad():
        model(torch.randn(*input_shape))
    for handle in handles:
        handle.remove()
    return trace

