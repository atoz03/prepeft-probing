from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from prepeft.peft.vera import SharedVeRABank


def _slice_range(out_features: int, kind: str) -> tuple[int, int]:
    if out_features % 3 != 0:
        raise ValueError(f"qkv out_features 无法三等分：{out_features}")
    d = out_features // 3
    kind = str(kind).lower()
    if kind == "q":
        return 0, d
    if kind == "k":
        return d, 2 * d
    if kind == "v":
        return 2 * d, 3 * d
    if kind == "qkv":
        return 0, 3 * d
    raise ValueError(f"不支持的 target_submodule：{kind}（仅支持 q/k/v/qkv）")


class FusedQKVLoRA(nn.Module):
    """
    面向 fused qkv 的 LoRA：
    - base: nn.Linear(in_features=D, out_features=3D, bias=可选)
    - 仅对选定 slice（q/k/v 或 qkv）注入可训练低秩增量，其余输出保持 base 不变
    """

    def __init__(self, base: nn.Linear, kind: str, r: int, alpha: int, dropout: float) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("r 必须为正整数")
        self.base = base
        self.kind = str(kind).lower()
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = self.alpha / self.r
        self.drop = nn.Dropout(p=float(dropout))

        start, end = _slice_range(base.out_features, self.kind)
        self._start = start
        self._end = end
        out_slice = end - start

        self.A = nn.Parameter(torch.zeros(self.r, base.in_features))
        self.B = nn.Parameter(torch.zeros(out_slice, self.r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

        # 冻结 base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        x_d = self.drop(x)
        delta = (x_d @ self.A.t()) @ self.B.t()  # [..., out_slice]
        if self._start == 0 and self._end == y.shape[-1]:
            return y + delta * self.scaling
        y = y.clone()
        y[..., self._start : self._end] = y[..., self._start : self._end] + delta * self.scaling
        return y


class FusedQKVIA3(nn.Module):
    """
    面向 fused qkv 的 IA3：对选定 slice 的输出通道做可训练缩放。
    """

    def __init__(self, base: nn.Linear, kind: str) -> None:
        super().__init__()
        self.base = base
        self.kind = str(kind).lower()
        start, end = _slice_range(base.out_features, self.kind)
        self._start = start
        self._end = end
        self.scale = nn.Parameter(torch.ones(end - start))

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self._start == 0 and self._end == y.shape[-1]:
            return y * self.scale
        y = y.clone()
        y[..., self._start : self._end] = y[..., self._start : self._end] * self.scale
        return y


class FusedQKVVeRA(nn.Module):
    """
    面向 fused qkv 的 VeRA（与 toy 保持同口径）：
    - 仅训练 lambda_b（长度 r）与 lambda_d（长度 out_slice）
    - A/B 来自共享 bank，固定随机
    """

    def __init__(self, base: nn.Linear, kind: str, bank: SharedVeRABank, seed: int) -> None:
        super().__init__()
        self.base = base
        self.kind = str(kind).lower()
        start, end = _slice_range(base.out_features, self.kind)
        self._start = start
        self._end = end
        out_slice = end - start

        r = int(bank.A.shape[0])
        self.r = r
        self.lambda_b = nn.Parameter(torch.ones(r))
        self.lambda_d = nn.Parameter(torch.ones(out_slice))

        self.A = bank.A[:, : base.in_features]
        self.B = bank.B[start:end, :]

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        _ = seed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        ax = x @ self.A.t()  # [..., r]
        ax = ax * self.lambda_b
        bax = ax @ self.B.t()  # [..., out_slice]
        bax = bax * self.lambda_d
        if self._start == 0 and self._end == y.shape[-1]:
            return y + bax
        y = y.clone()
        y[..., self._start : self._end] = y[..., self._start : self._end] + bax
        return y


class FusedQKVDelta(nn.Module):
    """
    “Partial-Tuning”的可训练增量（全秩但仅覆盖 slice）：
    y = Wx + Δx，其中 Δ 仅对 q/k/v 或 qkv 的行生效
    """

    def __init__(self, base: nn.Linear, kind: str) -> None:
        super().__init__()
        self.base = base
        self.kind = str(kind).lower()
        start, end = _slice_range(base.out_features, self.kind)
        self._start = start
        self._end = end
        out_slice = end - start
        self.delta_weight = nn.Parameter(torch.zeros(out_slice, base.in_features))
        nn.init.zeros_(self.delta_weight)

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        delta = F.linear(x, self.delta_weight, bias=None)  # [..., out_slice]
        if self._start == 0 and self._end == y.shape[-1]:
            return y + delta
        y = y.clone()
        y[..., self._start : self._end] = y[..., self._start : self._end] + delta
        return y
