from __future__ import annotations

import torch
from torch import nn

from prepeft.model.locate_modules import iter_qkv_linears
from prepeft.perturb.base import Perturbation, TargetSpec


class PathNoisePerturbation(Perturbation):
    """
    基于 SVD 的路径扰动（toy）：构造低秩“旁路”并与原路径加权混合。

    论文公式（methodology.tex）：
    PathNoise: (1-α)·qkv(e) + α·qkv'(e)

    实现要点：
    - qkv' 的形状由原权重矩阵 W 的 SVD 分解构造：W≈U·S·V
    - 低秩旁路采用 rank=r 的下采样/上采样结构：down=U_r·sqrt(S_r), up=sqrt(S_r)·V_r
    - 为避免 qkv'(e) 退化成“rank-r 最优近似”导致旁路过于接近原路（扰动过小），
      默认在 r 维潜空间引入一个可复现的正交混合矩阵 M（由 seed 生成）：
        W_bypass = down · M · up
      若 mode="approx"，则退化为 M=I（等价于 rank-r 近似）。
    """

    def __init__(self, rank: int = 4, *, mode: str = "bypass") -> None:
        super().__init__()
        self.rank = rank
        self.mode = str(mode).strip().lower()

        if self.mode not in {"bypass", "approx"}:
            raise ValueError("PathNoisePerturbation.mode 只能是 'bypass' 或 'approx'")

    @staticmethod
    def _orthogonal_mix(r: int, *, seed: int) -> torch.Tensor:
        """
        生成 r×r 的正交矩阵（CPU float32），用于旁路潜空间混合。

        约束：
        - 可复现：由 seed 控制，不污染全局 RNG
        - 数值稳定：用 QR 分解并固定符号
        """
        if r <= 0:
            return torch.empty((0, 0), device="cpu", dtype=torch.float32)

        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        a = torch.randn((r, r), generator=g, device="cpu", dtype=torch.float32)
        q, rr = torch.linalg.qr(a, mode="reduced")
        # 固定 Q 的符号：让 R 对角线为正，避免同一 seed 因符号不定导致不一致
        diag = torch.diag(rr)
        sgn = torch.sign(diag)
        sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        q = q * sgn
        return q

    def apply(self, model: nn.Module, target: TargetSpec, strength: float, seed: int) -> None:
        if self._applied:
            return
        for loc in iter_qkv_linears(model):
            if loc.layer_idx not in target.layer_indices:
                continue
            mod = self._save_weight(model, loc.name)
            w = mod.weight.detach()
            if loc.row_range is None:
                # CPU SVD 更稳定
                w_cpu = w.to(device="cpu", dtype=torch.float32)
                u, s, vh = torch.linalg.svd(w_cpu, full_matrices=False)
                r = min(self.rank, s.numel())
                # 论文描述：用 U ⊗ S_u 与 S_v ⊗ V 构造新路径，其中 S_u=S_v=sqrt(S)
                # 这里按 rank-r 截断，等价于 LoRA 风格的低秩路径。
                sqrt_s = torch.sqrt(s[:r])
                down = u[:, :r] * sqrt_s  # [out, r]
                up = sqrt_s[:, None] * vh[:r, :]  # [r, in]
                if self.mode == "approx":
                    w_bypass = down @ up
                else:
                    m = self._orthogonal_mix(r, seed=int(seed) + 31)
                    w_bypass = down @ m @ up
                mixed = (1.0 - float(strength)) * w_cpu + float(strength) * w_bypass
                mod.weight.data.copy_(mixed.to(device=mod.weight.device, dtype=mod.weight.dtype))
            else:
                s0, e0 = loc.row_range
                w0 = w[s0:e0].to(device="cpu", dtype=torch.float32)
                u, s, vh = torch.linalg.svd(w0, full_matrices=False)
                r = min(self.rank, s.numel())
                sqrt_s = torch.sqrt(s[:r])
                down = u[:, :r] * sqrt_s
                up = sqrt_s[:, None] * vh[:r, :]
                if self.mode == "approx":
                    w_bypass = down @ up
                else:
                    m = self._orthogonal_mix(r, seed=int(seed) + 31)
                    w_bypass = down @ m @ up
                mixed = (1.0 - float(strength)) * w0 + float(strength) * w_bypass
                mod.weight.data[s0:e0].copy_(
                    mixed.to(device=mod.weight.device, dtype=mod.weight.dtype)
                )
        self._applied = True
