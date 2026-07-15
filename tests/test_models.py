from __future__ import annotations

import torch

from src.models import BasicResidualBlock, build_model
from src.utils import count_trainable_parameters


def test_plain_and_residual_output_shape() -> None:
    inputs = torch.randn(4, 3, 32, 32)
    for model_name in ["plain", "residual"]:
        model = build_model(model_name)
        outputs = model(inputs)
        assert outputs.shape == (4, 10)


def test_residual_downsampling_shape() -> None:
    block = BasicResidualBlock(16, 32, stride=2, shortcut="A")
    outputs = block(torch.randn(2, 16, 32, 32))
    assert outputs.shape == (2, 32, 16, 16)


def test_zero_residual_branch_preserves_nonnegative_identity() -> None:
    block = BasicResidualBlock(16, 16)
    block.eval()
    for module in [block.conv1, block.conv2]:
        torch.nn.init.zeros_(module.weight)
    block.bn1.weight.data.fill_(1.0)
    block.bn1.bias.data.zero_()
    block.bn2.weight.data.fill_(1.0)
    block.bn2.bias.data.zero_()
    inputs = torch.rand(2, 16, 8, 8)
    with torch.no_grad():
        outputs = block(inputs)
    assert torch.allclose(outputs, inputs, atol=1e-6)


def test_option_a_resnet_matches_plain_parameter_count() -> None:
    plain = build_model("plain", shortcut="A")
    residual = build_model("residual", shortcut="A")
    assert count_trainable_parameters(plain) == count_trainable_parameters(residual)

