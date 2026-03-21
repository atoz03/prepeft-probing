import pytest
import torch
from torch import nn

from prepeft.utils.trainable_state import (
    apply_trainable_state,
    resolve_layerwise_trainable_state_path,
)


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(3, 2, bias=False)


def test_apply_trainable_state_copies_weights() -> None:
    m = _Tiny()
    before = m.l1.weight.detach().clone()
    state = {"l1.weight": torch.zeros_like(m.l1.weight.detach().cpu())}

    apply_trainable_state(m, state, strict=True)

    assert torch.allclose(m.l1.weight.detach().cpu(), torch.zeros_like(before.cpu()))


def test_apply_trainable_state_strict_missing_raises() -> None:
    m = _Tiny()
    state = {"nope.weight": torch.zeros((1, 1))}
    with pytest.raises(KeyError):
        apply_trainable_state(m, state, strict=True)


def test_resolve_layerwise_trainable_state_path_formats_and_validates(tmp_path) -> None:
    # 构造一个最小的 Stage0/逐层 PEFT 目录树
    peft_root = tmp_path / "runs"
    target = (
        peft_root / "internvl2_1b" / "lora" / "seed2234" / "lr4e-5" / "layer7" / "trainable_states"
    )
    target.mkdir(parents=True)
    (target / "layer7_repeat0.pt").write_bytes(b"dummy")

    p = resolve_layerwise_trainable_state_path(
        peft_root=peft_root,
        backbone="internvl2_1b",
        method="lora",
        seed="2234",
        lr="4e-5",
        layer=7,
        repeat=0,
    )
    assert p.name == "layer7_repeat0.pt"
    assert p.exists()

    with pytest.raises(FileNotFoundError):
        resolve_layerwise_trainable_state_path(
            peft_root=peft_root,
            backbone="internvl2_1b",
            method="lora",
            seed="2234",
            lr="4e-5",
            layer=8,
            repeat=0,
        )
