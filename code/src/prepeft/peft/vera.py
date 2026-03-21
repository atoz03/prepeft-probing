from __future__ import annotations

import math

import torch
from torch import nn


class SharedVeRABank(nn.Module):
    """
    VeRA 的共享低秩矩阵库（toy 版本）：
    - A: [r, in_features_max]，B: [out_features_max, r]
    - A/B 固定随机，不参与训练
    """

    def __init__(self, r: int, in_features_max: int, out_features_max: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        A = torch.randn(r, in_features_max, generator=g) / math.sqrt(in_features_max)
        B = torch.randn(out_features_max, r, generator=g) / math.sqrt(r)
        self.register_buffer("A", A)
        self.register_buffer("B", B)


class VeRALinear(nn.Module):
    """
    toy 版 VeRA（参考 HuggingFace PEFT 的描述）：
    y = Wx + (lambda_d * (B @ (lambda_b * (A @ x))))
    其中 A/B 为全局共享随机矩阵，lambda_b（长度 r）与 lambda_d（长度 out_features）为可训练向量。
    """

    def __init__(self, base: nn.Linear, bank: SharedVeRABank, seed: int) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        r = int(bank.A.shape[0])
        self.r = r

        # 每层只训练两条向量
        self.lambda_b = nn.Parameter(torch.ones(r))
        self.lambda_d = nn.Parameter(torch.ones(base.out_features))

        # 记录可用切片（toy 默认所有层同维度，这里仍按通用实现写）
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.A = bank.A[:, : self.in_features]
        self.B = bank.B[: self.out_features, :]

        # seed 仅用于保持初始化一致性（当前用 ones）
        _ = seed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        # x: [..., in_features]
        ax = x @ self.A.t()  # [..., r]
        ax = ax * self.lambda_b  # [..., r]
        bax = ax @ self.B.t()  # [..., out_features]
        bax = bax * self.lambda_d  # [..., out_features]
        return y + bax
