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


def qwen25vl_num_vision_layers(model: nn.Module) -> int:
    """
    Qwen2.5-VL 的视觉编码器层数（ViT blocks 数）。
    约定：transformers 的 Qwen2_5_VLForConditionalGeneration。
    """
    # transformers>=4.41 的实现：model.model.visual.blocks
    return int(len(model.model.visual.blocks))  # type: ignore[attr-defined]


def freeze_all_params(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def _find_lm_head(model: nn.Module) -> tuple[str, nn.Module] | None:
    """
    尝试定位语言头（通常叫 lm_head）。用于“adapter + 语言头”联合训练。

    说明：
    - 不同 HF 模型/版本下 lm_head 的挂载路径可能不同，这里用“显式候选 + 扫描兜底”。
    - 若权重 tying（lm_head.weight 与 embed_tokens.weight 共享），训练语言头会同时影响词嵌入，
      这是模型设计决定的。
    """
    candidates = [
        "lm_head",
        "model.lm_head",
        "language_model.lm_head",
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


@dataclass
class Qwen25VLLayerPatch:
    """
    对 Qwen2.5-VL 的单层 ViT 注入 PEFT/解冻策略，并支持 restore。

    视觉模块路径（transformers>=4.41）：
    - QKV：model.visual.blocks.<i>.attn.qkv  (nn.Linear, fused qkv)
    - Norm：model.visual.blocks.<i>.norm1 / norm2（通常是 RMSNorm）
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

    _saved: dict[str, Any] | None = None
    _vera_bank: SharedVeRABank | None = None

    def apply(self, model: nn.Module, *, freeze: bool = True) -> None:
        """
        应用补丁。

        参数：
        - freeze：是否在本次 apply 前先冻结全模型参数（requires_grad=False）。
          多层联合训练时，应仅对第一个 patch 传 freeze=True，后续 patch 传 False，
          否则会把前面已经解冻/注入的层再次冻结，导致“看似在训练但实际没训到”。
        """
        self._saved = {}
        if freeze:
            freeze_all_params(model)

        method = str(self.method).lower()
        t = str(self.target_submodule).lower()

        qkv_name = f"model.visual.blocks.{self.layer_idx}.attn.qkv"
        norm1_name = f"model.visual.blocks.{self.layer_idx}.norm1"
        norm2_name = f"model.visual.blocks.{self.layer_idx}.norm2"
        mlp_name = f"model.visual.blocks.{self.layer_idx}.mlp"

        if bool(self.train_lm_head):
            found = _find_lm_head(model)
            if found is None:
                raise RuntimeError("未能定位 lm_head（无法启用 train_lm_head）")
            lm_head_name, lm_head = found
            # 保存语言头参数快照，便于 repeat/不同层之间 restore（防止“越训越偏”污染对比）
            self._saved["__lm_head__"] = {
                "name": lm_head_name,
                "state": {n: p.detach().clone() for n, p in lm_head.named_parameters(recurse=True)},
            }
            for p in lm_head.parameters():
                p.requires_grad_(True)

        if method in {"lora", "vera", "ia3", "partial"}:
            qkv = get_module(model, qkv_name)
            if not isinstance(qkv, nn.Linear):
                raise TypeError(f"目标不是 nn.Linear：{qkv_name} -> {type(qkv)}")
            self._saved[qkv_name] = qkv
            device = qkv.weight.device
            dtype = qkv.weight.dtype

            if method == "lora":
                set_module(
                    model,
                    qkv_name,
                    FusedQKVLoRA(
                        base=qkv,
                        kind=t,
                        r=self.lora_r,
                        alpha=self.lora_alpha,
                        dropout=self.lora_dropout,
                    ).to(device=device, dtype=dtype),
                )
                return

            if method == "ia3":
                set_module(
                    model, qkv_name, FusedQKVIA3(base=qkv, kind=t).to(device=device, dtype=dtype)
                )
                return

            if method == "vera":
                if self._vera_bank is None:
                    self._vera_bank = SharedVeRABank(
                        r=self.vera_r,
                        in_features_max=int(qkv.in_features),
                        out_features_max=int(qkv.out_features),
                        seed=self.seed,
                    )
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
                set_module(
                    model, qkv_name, FusedQKVDelta(base=qkv, kind=t).to(device=device, dtype=dtype)
                )
                return

        if method == "attn":
            # 强基线：仅解冻该层注意力的 fused qkv 权重（不注入 LoRA/VeRA/IA3）。
            qkv = get_module(model, qkv_name)
            if not isinstance(qkv, nn.Linear):
                raise TypeError(f"目标不是 nn.Linear：{qkv_name} -> {type(qkv)}")
            self._saved[qkv_name] = {n: p.detach().clone() for n, p in qkv.named_parameters()}
            for p in qkv.parameters():
                p.requires_grad_(True)
            return

        if method == "mlp":
            # 强基线：仅解冻该层 MLP/FFN（不注入 LoRA/VeRA/IA3）。
            # 不同 transformers 版本的命名可能略有差异，这里做“候选 + 扫描兜底”。
            mlp = None
            for cand in [
                mlp_name,
                f"model.visual.blocks.{self.layer_idx}.ffn",
                f"model.visual.blocks.{self.layer_idx}.feed_forward",
            ]:
                try:
                    mod = get_module(model, cand)
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(mod, nn.Module) and any(True for _ in mod.parameters(recurse=True)):
                    mlp_name = cand
                    mlp = mod
                    break

            if mlp is None:
                prefix = f"model.visual.blocks.{self.layer_idx}."
                hits: list[tuple[str, nn.Module]] = []
                for name, mod in model.named_modules():
                    if not name.startswith(prefix):
                        continue
                    if not (name.endswith(".mlp") or name.endswith(".ffn")):
                        continue
                    if not isinstance(mod, nn.Module):
                        continue
                    if not any(True for _ in mod.parameters(recurse=True)):
                        continue
                    hits.append((name, mod))
                if hits:
                    hits.sort(key=lambda x: len(x[0]))
                    mlp_name, mlp = hits[0]

            if mlp is None:
                raise RuntimeError(f"未能定位 Qwen2.5-VL 视觉 MLP 子模块：layer={self.layer_idx}")

            self._saved[mlp_name] = {
                n: p.detach().clone() for n, p in mlp.named_parameters(recurse=True)
            }
            for p in mlp.parameters():
                p.requires_grad_(True)
            return

        if method == "layernorm":
            # Qwen 视觉 block 通常是 RMSNorm，但这里按“norm 参数可训练”口径处理
            norm1 = get_module(model, norm1_name)
            norm2 = get_module(model, norm2_name)
            # 记录参数快照，便于 restore（避免污染后续层/方法）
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
                # restore 失败不应阻塞后续实验；最坏情况只是“语言头被污染”，但下次 apply 会重新冻结
                pass
        for name, saved in self._saved.items():
            if name == "__lm_head__":
                continue
            if isinstance(saved, nn.Module):
                set_module(model, name, saved)
                continue
            mod = get_module(model, name)
            # norm 参数快照
            for p_name, p in mod.named_parameters():
                if p_name not in saved:
                    continue
                p.data.copy_(saved[p_name])
        self._saved = None
