from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import torch


def dtype_from_str(s: str) -> torch.dtype:
    s = str(s).lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"不支持的 dtype：{s}")


def load_internvl2_model_and_tokenizer(
    snapshot_dir: str, device: str, dtype: str
) -> tuple[Any, Any]:
    """
    从本地 snapshot 目录加载 InternVL2（trust_remote_code=True）。
    返回 (model, tokenizer)。
    """
    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 transformers 相关依赖。请先执行："
            'cd "code" && "../.venv/bin/python" -m pip install -e ".[internvl2]"'
        ) from e

    path = str(Path(snapshot_dir).expanduser().resolve())
    model = AutoModel.from_pretrained(
        path,
        torch_dtype=dtype_from_str(dtype),
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        trust_remote_code=True,
    )
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    # 关键修复：
    # InternVL2 的 forward 会用 self.img_context_token_id 去定位需要注入 ViT embedding 的 token。
    # 但通过 AutoModel.from_pretrained 加载后该字段可能为 None，导致 (input_ids == None) 直接返回 Python bool，
    # 进而触发 shape mismatch 与 AttributeError。
    # 在训练/评测（forward 路径）前显式设置为 tokenizer 中 <IMG_CONTEXT> 的 id。
    try:
        img_ctx_id = int(tok("<IMG_CONTEXT>", add_special_tokens=False).input_ids[0])
        setattr(model, "img_context_token_id", img_ctx_id)
    except Exception:  # noqa: BLE001
        # 若 tokenizer 不支持该 token（理论上不应发生），保持默认行为并由上层报错定位。
        pass
    model.to(torch.device(device))
    return model, tok


def get_conv_template_getter(model: Any):
    """
    从 dynamic module 中导入 get_conv_template（用于构造训练 prompt）。
    """
    base = str(model.__module__).rsplit(".", 1)[0]
    conv = importlib.import_module(base + ".conversation")
    return conv.get_conv_template  # type: ignore[attr-defined]
