from __future__ import annotations

import torch
from torch import nn

from prepeft.model.locate_modules import iter_qkv_linears
from prepeft.perturb.base import Perturbation, TargetSpec, _set_module


class _AddNoiseWrapper(nn.Module):
    """
    论文定义（AddNoise）：在 qkv(e) 输出上做加性高斯扰动。

    y = qkv(e) + α·ε,  ε ~ N(0, I)
    """

    def __init__(self, base: nn.Linear, *, strength: float, seed: int) -> None:
        super().__init__()
        self.base = base
        self.strength = float(strength)
        self.seed = int(seed)
        self._g: torch.Generator | None = None
        self._g_device: torch.device | None = None

    @property
    def weight(self) -> torch.nn.Parameter:  # noqa: D401
        # 兼容测试与外部工具：扰动不应改变权重，但包裹后仍应可访问原线性层权重。
        return self.base.weight

    @property
    def bias(self) -> torch.nn.Parameter | None:  # noqa: D401
        return self.base.bias

    def _get_generator(self, device: torch.device) -> torch.Generator:
        if self._g is None or self._g_device != device:
            g = torch.Generator(device=device)
            g.manual_seed(self.seed)
            self._g = g
            self._g_device = device
        return self._g

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        y = self.base(x)
        if self.strength == 0.0:
            return y
        g = self._get_generator(y.device)
        noise = torch.randn(y.shape, generator=g, device=y.device, dtype=y.dtype)
        y.add_(noise * self.strength)
        return y


class AddNoisePerturbation(Perturbation):
    def apply(self, model: nn.Module, target: TargetSpec, strength: float, seed: int) -> None:
        """
        对齐论文：AddNoise 作用在 qkv(e) 的输出路径，而不是直接改写权重。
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
            wrapped = _AddNoiseWrapper(orig, strength=float(strength), seed=int(seed) + 17)
            _set_module(model, loc.name, wrapped)

        self._applied = True
