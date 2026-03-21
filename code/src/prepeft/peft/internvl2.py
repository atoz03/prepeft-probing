from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from prepeft.peft.fused_qkv import FusedQKVDelta, FusedQKVIA3, FusedQKVLoRA, FusedQKVVeRA
from prepeft.peft.vera import SharedVeRABank
from prepeft.utils.modules import get_module, set_module

logger = logging.getLogger(__name__)


def internvl2_num_vision_layers(model: nn.Module) -> int:
    return int(len(model.vision_model.encoder.layers))  # type: ignore[attr-defined]


def freeze_all_params(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def _find_lm_head(model: nn.Module) -> tuple[str, nn.Module] | None:
    """
    InternVL2 的语言头定位（通常叫 lm_head）。
    """
    candidates = [
        "lm_head",
        "language_model.lm_head",
        "model.lm_head",
        "model.language_model.lm_head",
    ]
    for name in candidates:
        try:
            mod = get_module(model, name)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(mod, nn.Module) and any(True for _ in mod.parameters(recurse=True)):
            return name, mod
    for name, mod in model.named_modules():
        if not name:
            continue
        if name.endswith("lm_head") and any(True for _ in mod.parameters(recurse=True)):
            return name, mod
    return None


def _find_mlp_projector(model: nn.Module) -> tuple[str, nn.Module] | None:
    """
    InternVL2 的视觉→语言投影（MLP projector）定位。

    在 OpenGVLab/InternVL2-1B（trust_remote_code）下，通常是顶层的 `mlp1`（nn.Sequential）。
    """
    candidates = [
        "mlp1",
        "model.mlp1",
    ]
    for name in candidates:
        try:
            mod = get_module(model, name)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(mod, nn.Module) and any(True for _ in mod.parameters(recurse=True)):
            return name, mod
    return None


def _find_llm_last_layer(model: nn.Module) -> tuple[str, nn.Module] | None:
    """
    InternVL2 的语言模型最后一层（decoder layer）定位。

    目的：允许“解冻并训练 LLM 的最后一个 block”，用于刷分验证。
    注意：这里返回的是“最后一层模块”本身（例如 language_model.model.layers.23），层号为 0-based。
    """
    candidates = [
        "language_model.model.layers",
        "model.language_model.model.layers",
        "language_model.layers",
        "model.language_model.layers",
    ]
    layers_mod: nn.Module | None = None
    layers_name: str | None = None
    for name in candidates:
        try:
            mod = get_module(model, name)
        except Exception:  # noqa: BLE001
            continue
        # ModuleList / list-like：需要支持 len() 与 __getitem__
        try:
            n = int(len(mod))  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001
            continue
        if n <= 0:
            continue
        layers_mod = mod  # noqa: F841
        layers_name = name
        break
    if layers_name is None:
        return None
    try:
        last_idx = int(len(get_module(model, layers_name))) - 1  # type: ignore[arg-type]
        last_name = f"{layers_name}.{last_idx}"
        last_mod = get_module(model, last_name)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(last_mod, nn.Module) and any(True for _ in last_mod.parameters(recurse=True)):
        return last_name, last_mod
    return None


@dataclass
class InternVL2LayerPatch:
    """
    对 InternVL2 的单层 ViT 注入 PEFT/解冻策略，并支持 restore。
    """

    layer_idx: int
    method: str
    target_submodule: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    vera_r: int
    seed: int
    train_lm_head: bool = False
    train_mlp1: bool = False
    train_llm_last_layer: bool = False

    _saved: dict[str, Any] | None = None
    _vera_bank: SharedVeRABank | None = None

    def apply(self, model: nn.Module, *, freeze: bool = True) -> None:
        self._saved = {}
        if bool(freeze):
            freeze_all_params(model)

        method = str(self.method).lower()
        t = str(self.target_submodule).lower()
        qkv_name = f"vision_model.encoder.layers.{self.layer_idx}.attn.qkv"
        norm1_name = f"vision_model.encoder.layers.{self.layer_idx}.norm1"
        norm2_name = f"vision_model.encoder.layers.{self.layer_idx}.norm2"

        if bool(self.train_mlp1):
            found = _find_mlp_projector(model)
            if found is None:
                raise RuntimeError("未能定位 mlp1（无法启用 train_mlp1）")
            mlp_name, mlp = found
            self._saved["__mlp1__"] = {
                "name": mlp_name,
                "state": {n: p.detach().clone() for n, p in mlp.named_parameters(recurse=True)},
            }
            for p in mlp.parameters():
                p.requires_grad_(True)

        if bool(self.train_lm_head):
            found = _find_lm_head(model)
            if found is None:
                raise RuntimeError("未能定位 lm_head（无法启用 train_lm_head）")
            lm_head_name, lm_head = found
            self._saved["__lm_head__"] = {
                "name": lm_head_name,
                "state": {n: p.detach().clone() for n, p in lm_head.named_parameters(recurse=True)},
            }
            for p in lm_head.parameters():
                p.requires_grad_(True)

        if bool(self.train_llm_last_layer):
            found = _find_llm_last_layer(model)
            if found is None:
                raise RuntimeError(
                    "未能定位 language_model 的最后一层（无法启用 train_llm_last_layer）"
                )
            last_name, last_layer = found
            self._saved["__llm_last_layer__"] = {
                "name": last_name,
                "state": {
                    n: p.detach().clone() for n, p in last_layer.named_parameters(recurse=True)
                },
            }
            for p in last_layer.parameters():
                p.requires_grad_(True)

        if method in {"lora", "vera", "ia3", "partial"}:
            qkv = get_module(model, qkv_name)
            if not isinstance(qkv, nn.Linear):
                raise TypeError(f"目标不是 nn.Linear：{qkv_name} -> {type(qkv)}")
            self._saved[qkv_name] = qkv
            device = qkv.weight.device
            dtype = qkv.weight.dtype

            if method == "lora":
                m = FusedQKVLoRA(
                    base=qkv,
                    kind=t,
                    r=self.lora_r,
                    alpha=self.lora_alpha,
                    dropout=self.lora_dropout,
                ).to(device=device, dtype=dtype)
                set_module(
                    model,
                    qkv_name,
                    m,
                )
                return

            if method == "ia3":
                m = FusedQKVIA3(base=qkv, kind=t).to(device=device, dtype=dtype)
                set_module(model, qkv_name, m)
                return

            if method == "vera":
                # 默认共享 bank：同一次运行内所有层共用
                if self._vera_bank is None:
                    self._vera_bank = SharedVeRABank(
                        r=self.vera_r,
                        in_features_max=int(qkv.in_features),
                        out_features_max=int(qkv.out_features),
                        seed=self.seed,
                    )
                # 重要：bank 不是挂在 model 上的子模块，需要显式搬到同一设备/精度
                self._vera_bank = self._vera_bank.to(device=device, dtype=dtype)
                set_module(
                    model,
                    qkv_name,
                    FusedQKVVeRA(base=qkv, kind=t, bank=self._vera_bank, seed=self.seed).to(
                        device=device, dtype=dtype
                    ),
                )
                return

            if method == "partial":
                m = FusedQKVDelta(base=qkv, kind=t).to(device=device, dtype=dtype)
                set_module(model, qkv_name, m)
                return

        if method == "attn":
            qkv = get_module(model, qkv_name)
            if not isinstance(qkv, nn.Linear):
                raise TypeError(f"目标不是 nn.Linear：{qkv_name} -> {type(qkv)}")
            self._saved[qkv_name] = {n: p.detach().clone() for n, p in qkv.named_parameters()}
            for p in qkv.parameters():
                p.requires_grad_(True)
            return

        if method == "mlp":
            mlp_name = f"vision_model.encoder.layers.{self.layer_idx}.mlp"
            mlp = get_module(model, mlp_name)
            if not isinstance(mlp, nn.Module):
                raise TypeError(f"目标不是 nn.Module：{mlp_name} -> {type(mlp)}")
            self._saved[mlp_name] = {n: p.detach().clone() for n, p in mlp.named_parameters()}
            for p in mlp.parameters():
                p.requires_grad_(True)
            return

        if method == "layernorm":
            # 仅解冻该层 norm1/norm2
            norm1 = get_module(model, norm1_name)
            norm2 = get_module(model, norm2_name)
            if not isinstance(norm1, nn.LayerNorm) or not isinstance(norm2, nn.LayerNorm):
                raise TypeError(
                    f"LayerNorm 定位失败：{norm1_name}={type(norm1)} {norm2_name}={type(norm2)}"
                )
            # 记录原始参数（便于 restore，不污染后续层实验）
            self._saved[norm1_name] = {n: p.detach().clone() for n, p in norm1.named_parameters()}
            self._saved[norm2_name] = {n: p.detach().clone() for n, p in norm2.named_parameters()}
            for p in norm1.parameters():
                p.requires_grad_(True)
            for p in norm2.parameters():
                p.requires_grad_(True)
            return

        raise ValueError(f"未知 method：{self.method}")

    def restore(self, model: nn.Module) -> None:
        if not self._saved:
            return
        mlp_saved = self._saved.get("__mlp1__")
        if isinstance(mlp_saved, dict) and "name" in mlp_saved and "state" in mlp_saved:
            try:
                mlp_mod = get_module(model, str(mlp_saved["name"]))
                state = mlp_saved["state"]
                if isinstance(state, dict):
                    for p_name, p in mlp_mod.named_parameters(recurse=True):
                        if p_name in state and isinstance(state[p_name], torch.Tensor):
                            p.data.copy_(state[p_name])
            except Exception:  # noqa: BLE001
                pass
        lm_head_saved = self._saved.get("__lm_head__")
        if isinstance(lm_head_saved, dict) and "name" in lm_head_saved and "state" in lm_head_saved:
            try:
                lm_mod = get_module(model, str(lm_head_saved["name"]))
                state = lm_head_saved["state"]
                if isinstance(state, dict):
                    for p_name, p in lm_mod.named_parameters(recurse=True):
                        if p_name in state and isinstance(state[p_name], torch.Tensor):
                            p.data.copy_(state[p_name])
            except Exception:  # noqa: BLE001
                pass
        llm_last_saved = self._saved.get("__llm_last_layer__")
        if (
            isinstance(llm_last_saved, dict)
            and "name" in llm_last_saved
            and "state" in llm_last_saved
        ):
            try:
                llm_mod = get_module(model, str(llm_last_saved["name"]))
                state = llm_last_saved["state"]
                if isinstance(state, dict):
                    for p_name, p in llm_mod.named_parameters(recurse=True):
                        if p_name in state and isinstance(state[p_name], torch.Tensor):
                            p.data.copy_(state[p_name])
            except Exception:  # noqa: BLE001
                pass
        for name, saved in self._saved.items():
            if name == "__lm_head__":
                continue
            if name == "__mlp1__":
                continue
            if name == "__llm_last_layer__":
                continue
            if isinstance(saved, nn.Module):
                set_module(model, name, saved)
                continue
            mod = get_module(model, name)
            for p_name, p in mod.named_parameters():
                if p_name in saved:
                    p.data.copy_(saved[p_name])
        self._saved = None
