from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LocatedLinear:
    layer_idx: int
    kind: str  # q/k/v
    name: str
    module: nn.Linear
    row_range: tuple[int, int] | None = None  # fused qkv 时用于切片（[start,end) 行）


def iter_qkv_linears(model: nn.Module) -> Iterable[LocatedLinear]:
    """
    约定：模型具备类似 `blocks.<i>.attn.{q,k,v}_proj` 的命名结构（toy 默认符合）。
    若你接入其他模型，可在此扩展定位规则。
    """
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        # InternVL2 / ViT fused qkv：vision_model.encoder.layers.<i>.attn.qkv
        if name.endswith(".attn.qkv") and ".vision_model.encoder.layers." in f".{name}.":
            layer_idx = _parse_internvl2_layer_idx(name)
            out_features = int(module.out_features)
            if out_features % 3 != 0:
                continue
            d = out_features // 3
            yield LocatedLinear(
                layer_idx=layer_idx, kind="q", name=name, module=module, row_range=(0, d)
            )
            yield LocatedLinear(
                layer_idx=layer_idx, kind="k", name=name, module=module, row_range=(d, 2 * d)
            )
            yield LocatedLinear(
                layer_idx=layer_idx, kind="v", name=name, module=module, row_range=(2 * d, 3 * d)
            )
            continue
        # Qwen2.5-VL 视觉 ViT fused qkv：model.visual.blocks.<i>.attn.qkv
        if name.endswith(".attn.qkv") and ".visual.blocks." in f".{name}.":
            layer_idx = _parse_layer_idx(name)
            out_features = int(module.out_features)
            if out_features % 3 != 0:
                continue
            d = out_features // 3
            yield LocatedLinear(
                layer_idx=layer_idx, kind="q", name=name, module=module, row_range=(0, d)
            )
            yield LocatedLinear(
                layer_idx=layer_idx, kind="k", name=name, module=module, row_range=(d, 2 * d)
            )
            yield LocatedLinear(
                layer_idx=layer_idx, kind="v", name=name, module=module, row_range=(2 * d, 3 * d)
            )
            continue
        if ".attn.q_proj" in name:
            layer_idx = _parse_layer_idx(name)
            yield LocatedLinear(layer_idx=layer_idx, kind="q", name=name, module=module)
        elif ".attn.k_proj" in name:
            layer_idx = _parse_layer_idx(name)
            yield LocatedLinear(layer_idx=layer_idx, kind="k", name=name, module=module)
        elif ".attn.v_proj" in name:
            layer_idx = _parse_layer_idx(name)
            yield LocatedLinear(layer_idx=layer_idx, kind="v", name=name, module=module)


def _parse_layer_idx(qualified_name: str) -> int:
    # 期望形如 blocks.12.attn.q_proj
    parts = qualified_name.split(".")
    for i, p in enumerate(parts):
        if p == "blocks" and i + 1 < len(parts):
            return int(parts[i + 1])
    raise ValueError(f"无法从模块名解析 layer_idx：{qualified_name}")


def _parse_internvl2_layer_idx(qualified_name: str) -> int:
    # 期望形如 vision_model.encoder.layers.12.attn.qkv
    parts = qualified_name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    raise ValueError(f"无法从模块名解析 InternVL2 layer_idx：{qualified_name}")


def get_weight_numpy(linear: nn.Linear) -> torch.Tensor:
    # 统一由调用方 `.detach().cpu().numpy()`，这里仅做类型提示
    return linear.weight
