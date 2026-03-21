from __future__ import annotations

import torch
from torch import nn

from prepeft.model.locate_modules import iter_qkv_linears
from prepeft.perturb.base import Perturbation, TargetSpec, _set_module


class _ActNoiseWrapper(nn.Module):
    """
    论文定义（ActNoise）：通过 Kaiming 初始化线性层 + ReLU 在前向注入扰动。

    论文公式（methodology.tex）：
    ActNoise:  φ(qkv(e)),  φ(·)=ReLU(W(·))

    说明：
    - 论文没有写 “+ qkv(e)” 的残差项，因此这里按“替换输出”实现；
    - 为了兼容统一的 strength 超参（α），实现为：y = α · ReLU(W_kaiming · qkv(e))。
    """

    def __init__(self, base: nn.Linear, *, strength: float, seed: int) -> None:
        super().__init__()
        self.base = base
        self.strength = float(strength)
        self.seed = int(seed)
        self.relu = nn.ReLU()

        inserted = nn.Linear(int(base.out_features), int(base.out_features), bias=False)
        # 使用固定 seed 的 Kaiming 初始化，确保可复现且不污染全局 RNG
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.manual_seed(self.seed)
            nn.init.kaiming_uniform_(inserted.weight, a=5**0.5)
        self.inserted = inserted.to(device=base.weight.device, dtype=base.weight.dtype)

    @property
    def weight(self) -> torch.nn.Parameter:  # noqa: D401
        # 兼容测试与外部工具：扰动不应改变权重，但包裹后仍应可访问原线性层权重。
        return self.base.weight

    @property
    def bias(self) -> torch.nn.Parameter | None:  # noqa: D401
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.strength == 0.0:
            return y
        z = self.relu(self.inserted(y))
        return z * self.strength


class ActNoisePerturbation(Perturbation):
    def apply(self, model: nn.Module, target: TargetSpec, strength: float, seed: int) -> None:
        """
        对齐论文：ActNoise 作用在 qkv(e) 的输出路径（前向扰动），而非“权重加噪近似”。
        """
        if self._applied:
            return
        if str(target.submodule).strip().lower() != "qkv":
            raise ValueError("当前实现仅支持 target_submodule=qkv（对齐论文实验口径）")

        processed: set[str] = set()
        for loc in iter_qkv_linears(model):
            if loc.layer_idx not in target.layer_indices:
                continue
            # fused qkv 会被展开成 q/k/v 三条记录：确保只替换一次
            if loc.name in processed:
                continue
            processed.add(loc.name)

            orig = self._save_module(model, loc.name)
            if not isinstance(orig, nn.Linear):
                raise TypeError(f"目标模块不是 nn.Linear：{loc.name} -> {type(orig)}")
            wrapped = _ActNoiseWrapper(orig, strength=float(strength), seed=int(seed) + 23)
            _set_module(model, loc.name, wrapped)

        self._applied = True
