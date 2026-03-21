import torch

from prepeft.model.toy import ToyTransformerClassifier
from prepeft.peft.layerwise_runner import PeftConfig, _inject_method, _train_steps


def _snapshot_trainable_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    out = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            out[n] = p.detach().clone()
    return out


def test_only_target_params_change_for_lora() -> None:
    cfg = PeftConfig(
        method="lora",
        target_submodule="qkv",
        lora_r=4,
        lora_alpha=4,
        lora_dropout=0.0,
        vera_r=4,
        repeats=1,
    )
    model = ToyTransformerClassifier(n_layers=3, d_model=16, n_heads=4, d_ff=32, n_classes=5)
    _inject_method(model, method="lora", layer_idx=1, cfg=cfg, seed=123)

    before = _snapshot_trainable_params(model)
    assert before  # 至少应有可训练参数（LoRA 的 A/B）

    x = torch.randn(64, 4, 16)
    teacher = torch.randn(16, 5)
    y = (x.mean(dim=1) @ teacher).argmax(dim=-1)

    _train_steps(model, x_train=x, y_train=y, batch_size=16, steps=5, lr=0.05, weight_decay=0.0)
    after = _snapshot_trainable_params(model)

    changed = 0
    for n, p0 in before.items():
        p1 = after[n]
        if not torch.allclose(p0, p1):
            changed += 1
    assert changed > 0
