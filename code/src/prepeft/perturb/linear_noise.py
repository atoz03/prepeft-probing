from __future__ import annotations

import torch
from torch import nn

from prepeft.model.locate_modules import iter_qkv_linears
from prepeft.perturb.base import Perturbation, TargetSpec, _set_module


class _LinearNoiseWrapper(nn.Module):
    """
    论文定义（LinearNoise）：插入 Kaiming 初始化的线性层，对 qkv(e) 输出做线性变换。

    说明：
    - 论文报告：在 vision encoder 中插入任意 LinearNoise 会导致 VLM collapse（各基准=0.0），
      因此主表中省略该扰动。
    - 为了可控与可复现，这里把 strength 解释为“混合权重”：
      y = (1-w) * qkv(e) + w * W_kaiming(qkv(e))
    """

    def __init__(self, base: nn.Linear, *, strength: float, seed: int) -> None:
        super().__init__()
        self.base = base
        self.strength = float(strength)
        self.seed = int(seed)

        inserted = nn.Linear(int(base.out_features), int(base.out_features), bias=False)
        # 固定 seed 且不污染全局 RNG
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.manual_seed(self.seed)
            nn.init.kaiming_uniform_(inserted.weight, a=5**0.5)
        self.inserted = inserted.to(device=base.weight.device, dtype=base.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        w = float(self.strength)
        if w == 0.0:
            return y
        z = self.inserted(y)
        return (1.0 - w) * y + w * z


class LinearNoisePerturbation(Perturbation):
    def apply(self, model: nn.Module, target: TargetSpec, strength: float, seed: int) -> None:
        if self._applied:
            return
        if str(target.submodule).strip().lower() != "qkv":
            raise ValueError("当前实现仅支持 target_submodule=qkv（对齐论文实验口径）")

        processed: set[str] = set()
        for loc in iter_qkv_linears(model):
            if loc.layer_idx not in target.layer_indices:
                continue
            # fused qkv 会被 iter_qkv_linears 展开成 q/k/v 三条记录：这里确保只替换一次
            if loc.name in processed:
                continue
            processed.add(loc.name)
            orig = self._save_module(model, loc.name)
            if not isinstance(orig, nn.Linear):
                raise TypeError(f"目标模块不是 nn.Linear：{loc.name} -> {type(orig)}")
            wrapped = _LinearNoiseWrapper(orig, strength=float(strength), seed=int(seed) + 29)
            _set_module(model, loc.name, wrapped)
        self._applied = True
