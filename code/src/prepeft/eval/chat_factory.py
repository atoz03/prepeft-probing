from __future__ import annotations

from collections.abc import Callable
from typing import Any

from prepeft.eval.internvl2 import InternVL2Chat, InternVL2Config
from prepeft.eval.qwen25_vl import Qwen25VLChat, Qwen25VLConfig


def build_chat_fn_from_model_cfg(m: dict[str, Any]) -> Callable[[Any | None, str, int], str]:
    """
    从配置构建统一 chat_fn：
    - chat_fn(image, question, max_new_tokens) -> prediction(str)
    """
    model_type = str(m.get("type", "")).strip().lower()

    if model_type == "internvl2_hf":
        chat = InternVL2Chat(
            InternVL2Config(
                snapshot_dir=str(m["snapshot_dir"]),
                device=str(m.get("device", "cuda")),
                dtype=str(m.get("dtype", "bfloat16")),
                max_num_tiles=int(m.get("max_num_tiles", 12)),
                image_size=int(m.get("image_size", 448)),
            )
        )
        return lambda image, question, max_tokens: chat.chat(
            image, question, max_new_tokens=int(max_tokens)
        )

    if model_type in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
        chat = Qwen25VLChat(
            Qwen25VLConfig(
                snapshot_dir=str(m["snapshot_dir"]),
                device=str(m.get("device", "cuda")),
                dtype=str(m.get("dtype", "bfloat16")),
                answer_only=bool(m.get("answer_only", True)),
                use_fast=bool(m.get("use_fast", False)),
            )
        )
        return lambda image, question, max_tokens: chat.chat(
            image, question, max_new_tokens=int(max_tokens)
        )

    raise ValueError(f"未知 model.type：{model_type!r}（支持：internvl2_hf / qwen25_vl_hf）")
