from __future__ import annotations

from torch import nn


def set_partial_trainable(
    model: nn.Module, layer_indices: list[int], target_submodule: str
) -> None:
    """
    Partial-Tuning（toy 简化版）：只解冻指定层的指定子模块（q/k/v 或 qkv），其余冻结。
    """
    for p in model.parameters():
        p.requires_grad_(False)
    for i in layer_indices:
        attn = model.blocks[i].attn
        if target_submodule in ("q", "qkv"):
            for p in attn.q_proj.parameters():
                p.requires_grad_(True)
        if target_submodule in ("k", "qkv"):
            for p in attn.k_proj.parameters():
                p.requires_grad_(True)
        if target_submodule in ("v", "qkv"):
            for p in attn.v_proj.parameters():
                p.requires_grad_(True)
