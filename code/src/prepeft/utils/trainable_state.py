from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)


def resolve_layerwise_trainable_state_path(
    *,
    peft_root: str | Path,
    backbone: str,
    method: str,
    seed: str,
    lr: str,
    layer: int,
    repeat: int = 0,
    require_exists: bool = True,
) -> Path:
    """
    解析逐层 PEFT 产物中的 trainable_state 路径。

    目录约定（由 `peft.layerwise` / Stage0 产物生成）：
    - <peft_root>/<backbone>/<method>/seed{seed}/lr{lr}/layer{L}/trainable_states/
      layer{L}_repeat{R}.pt
    """
    if int(layer) < 0:
        raise ValueError(f"layer 不能为负数：{layer}")
    if int(repeat) < 0:
        raise ValueError(f"repeat 不能为负数：{repeat}")

    root = Path(peft_root).expanduser().resolve()
    layer_dir = (
        root / str(backbone) / str(method) / f"seed{seed}" / f"lr{lr}" / f"layer{int(layer)}"
    )
    p = layer_dir / "trainable_states" / f"layer{int(layer)}_repeat{int(repeat)}.pt"
    if require_exists and not p.exists():
        raise FileNotFoundError(f"trainable_state 不存在：{p}")
    return p


def load_trainable_state(path: str | Path) -> dict[str, torch.Tensor]:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"trainable_state 不存在：{p}")
    obj = torch.load(p, map_location="cpu")
    if not isinstance(obj, dict) or not all(isinstance(k, str) for k in obj):
        raise TypeError(f"trainable_state 格式异常（期望 dict[str, Tensor]）：{p}")
    state: dict[str, torch.Tensor] = {}
    for k, v in obj.items():
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"trainable_state 中存在非 Tensor：key={k!r} type={type(v)}")
        state[str(k)] = v
    return state


def apply_trainable_state(
    model: nn.Module,
    state: dict[str, torch.Tensor],
    *,
    strict: bool = True,
) -> None:
    """
    将 trainable_state（参数名->Tensor）写回模型参数。

    说明：
    - trainable_state 只包含 requires_grad=True 的子集参数；
    - 为了用于“评测口径切换不重训”，这里按参数名逐个 copy_；
    - strict=True 时，若出现无法匹配的 key，会直接报错（避免“悄悄没加载到”）。
    """
    params = dict(model.named_parameters())
    missing: list[str] = []
    shape_mismatch: list[str] = []

    for name, tensor_cpu in state.items():
        p = params.get(name)
        if p is None:
            missing.append(name)
            continue
        if tuple(p.shape) != tuple(tensor_cpu.shape):
            shape_mismatch.append(f"{name}: model={tuple(p.shape)} state={tuple(tensor_cpu.shape)}")
            continue
        t = tensor_cpu.to(device=p.device, dtype=p.dtype)
        p.data.copy_(t)

    if shape_mismatch:
        msg = "trainable_state 形状不匹配：\n" + "\n".join(shape_mismatch[:50])
        if len(shape_mismatch) > 50:
            msg += f"\n...（共 {len(shape_mismatch)} 项）"
        raise ValueError(msg)

    if missing and strict:
        msg = "trainable_state 中存在无法匹配的参数名：\n" + "\n".join(missing[:50])
        if len(missing) > 50:
            msg += f"\n...（共 {len(missing)} 项）"
        raise KeyError(msg)

    if missing:
        logger.warning("trainable_state 有 %d 个 key 未匹配（strict=False）", len(missing))
