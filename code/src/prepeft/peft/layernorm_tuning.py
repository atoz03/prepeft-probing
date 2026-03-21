from __future__ import annotations

from torch import nn


def set_layernorm_trainable(model: nn.Module, layer_indices: list[int]) -> None:
    """
    只解冻指定层的 LayerNorm 参数；其余全部冻结。
    约定：模型具备 blocks.<i>.ln1/ln2 和 ln_f。
    """
    for p in model.parameters():
        p.requires_grad_(False)
    for i in layer_indices:
        blk = model.blocks[i]
        for mod in [blk.ln1, blk.ln2]:
            for p in mod.parameters():
                p.requires_grad_(True)
