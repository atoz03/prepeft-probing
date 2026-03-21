import torch

from prepeft.model.toy import ToyTransformerClassifier
from prepeft.perturb.act_noise import ActNoisePerturbation
from prepeft.perturb.add_noise import AddNoisePerturbation
from prepeft.perturb.base import TargetSpec
from prepeft.perturb.path_noise import PathNoisePerturbation


def test_add_noise_apply_remove_is_reversible() -> None:
    model = ToyTransformerClassifier(n_layers=2, d_model=16, n_heads=4, d_ff=32, n_classes=3)
    model.eval()

    x = torch.randn(2, 4, 16)
    base_out = model(x).detach().clone()
    before_w = model.blocks[0].attn.q_proj.weight.detach().clone()

    p = AddNoisePerturbation()
    p.apply(model, target=TargetSpec(layer_indices=[0], submodule="qkv"), strength=0.1, seed=1)
    pert_out = model(x).detach().clone()
    after_w = model.blocks[0].attn.q_proj.weight.detach().clone()

    # AddNoise 对齐论文：扰动发生在前向输出路径，不应改写权重
    assert torch.allclose(before_w, after_w)
    assert not torch.allclose(base_out, pert_out)

    p.remove(model)
    restored_out = model(x).detach().clone()
    restored_w = model.blocks[0].attn.q_proj.weight.detach().clone()

    assert torch.allclose(before_w, restored_w)
    assert torch.allclose(base_out, restored_out)


def test_path_noise_cpu_svd_supports_bfloat16_weights() -> None:
    model = ToyTransformerClassifier(n_layers=2, d_model=16, n_heads=4, d_ff=32, n_classes=3)
    model.eval()

    # CPU 上 torch.linalg.svd 不支持 bfloat16；PathNoise 必须先转 float32 再做 SVD
    for blk in model.blocks:
        blk.attn.q_proj.weight.data = blk.attn.q_proj.weight.data.to(dtype=torch.bfloat16)
        blk.attn.k_proj.weight.data = blk.attn.k_proj.weight.data.to(dtype=torch.bfloat16)
        blk.attn.v_proj.weight.data = blk.attn.v_proj.weight.data.to(dtype=torch.bfloat16)

    before = model.blocks[0].attn.q_proj.weight.detach().clone()

    p = PathNoisePerturbation(rank=4)
    p.apply(model, target=TargetSpec(layer_indices=[0], submodule="qkv"), strength=0.5, seed=1)

    after = model.blocks[0].attn.q_proj.weight.detach().clone()
    assert after.dtype == torch.bfloat16
    assert not torch.allclose(before, after)

    p.remove(model)
    restored = model.blocks[0].attn.q_proj.weight.detach().clone()
    assert torch.allclose(before, restored)


def test_act_noise_apply_remove_is_reversible_and_changes_output() -> None:
    model = ToyTransformerClassifier(n_layers=2, d_model=16, n_heads=4, d_ff=32, n_classes=3)
    model.eval()

    x = torch.randn(2, 4, 16)
    base_out = model(x).detach().clone()
    before_w = model.blocks[0].attn.q_proj.weight.detach().clone()

    p = ActNoisePerturbation()
    p.apply(model, target=TargetSpec(layer_indices=[0], submodule="qkv"), strength=0.1, seed=1)
    pert_out = model(x).detach().clone()
    after_w = model.blocks[0].attn.q_proj.weight.detach().clone()

    # ActNoise 对齐论文：扰动发生在前向输出路径，不应改写权重
    assert torch.allclose(before_w, after_w)
    assert not torch.allclose(base_out, pert_out)

    p.remove(model)
    restored_out = model(x).detach().clone()
    restored_w = model.blocks[0].attn.q_proj.weight.detach().clone()

    assert torch.allclose(before_w, restored_w)
    assert torch.allclose(base_out, restored_out)
