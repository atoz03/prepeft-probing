import torch
from torch import nn

from prepeft.model.locate_modules import iter_qkv_linears


class _QwenLikeBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(4, 12, bias=False)


class _QwenLikeModel(nn.Module):
    def __init__(self, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.blocks = nn.ModuleList([_QwenLikeBlock() for _ in range(n_layers)])


def test_iter_qkv_linears_supports_qwen25vl_fused_qkv() -> None:
    m = _QwenLikeModel(n_layers=2)
    locs = list(iter_qkv_linears(m))

    # 每层 fused qkv 需要切成 q/k/v 三块
    assert len(locs) == 2 * 3

    by_layer = {(loc.layer_idx, loc.kind): loc for loc in locs}
    assert (0, "q") in by_layer
    assert (0, "k") in by_layer
    assert (0, "v") in by_layer
    assert (1, "q") in by_layer
    assert (1, "k") in by_layer
    assert (1, "v") in by_layer

    q0 = by_layer[(0, "q")]
    assert q0.name.endswith(".attn.qkv")
    assert q0.row_range == (0, 4)
    assert q0.module.weight.shape == torch.Size([12, 4])
