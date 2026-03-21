from __future__ import annotations

import torch
from torch import nn


class IA3Linear(nn.Module):
    """
    toy 版 IA3：对输出通道做可训练缩放
    y = (Wx) * s
    """

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = nn.Parameter(torch.ones(base.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        return y * self.scale
