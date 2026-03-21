from __future__ import annotations

from typing import Any

import re
import torch

from prepeft.eval.internvl2_preprocess import load_image_from_pil
from prepeft.model.internvl2_hf import dtype_from_str


_ANSWER_PREFIX_RE = re.compile(r"(?is)^\\s*(answer|答案)\\s*[:：]\\s*")
_MCQ_RE = re.compile(r"(?m)^\s*\(?[A-D]\)?[.:)]\s+")  # 选项行：A. / (A) / A)


def _looks_like_mcq(question: str) -> bool:
    q = str(question)
    if _MCQ_RE.search(q) is not None:
        return True
    # 常见“Options:”/“选项：”等
    if re.search(r"(?i)\\boptions\\b", q) is not None:
        return True
    if "选项" in q:
        return True
    return False


def _apply_universal_prompt(question: str) -> str:
    """
    通用 prompt 模板（适配 VQA/多选）：
    - System/Instruction：You are a helpful visual assistant. Answer concisely.
    - User：根据题型约束输出（多选只出字母；否则只出答案文本）
    - 强制输出格式：Answer: ...

    注意：评测侧会做后处理，把 "Answer:" 前缀去掉，避免影响 exact_match。
    """
    system = "You are a helpful visual assistant.\nAnswer concisely."
    if _looks_like_mcq(question):
        constraint = "Return only the option letter (A/B/C/D)."
    else:
        constraint = "Return only the final answer."
    q = str(question).strip()
    return f"{system}\n\n{constraint}\n\n{q}\n\nAnswer:"


def _postprocess_prediction(pred: str, *, question: str) -> str:
    """
    将模型输出规整到“仅答案”，避免额外前缀导致 exact_match 失败。
    """
    s = str(pred).strip()
    s = _ANSWER_PREFIX_RE.sub("", s).strip()
    if _looks_like_mcq(question):
        m = re.search(r"\b([A-D])\b", s.strip().upper())
        if m:
            return m.group(1)
    return s


@torch.no_grad()
def internvl2_chat(
    *,
    model: Any,
    tokenizer: Any,
    image: Any | None,
    question: str,
    max_new_tokens: int,
    image_size: int,
    max_num_tiles: int,
    dtype: str,
    device: str,
    prompt_template: str | None = None,
) -> str:
    generation_config = {"max_new_tokens": int(max_new_tokens), "do_sample": False}
    pixel_values = None
    raw_question = str(question)
    if image is not None:
        pv = load_image_from_pil(image, input_size=int(image_size), max_num=int(max_num_tiles))
        pixel_values = pv.to(device=torch.device(device), dtype=dtype_from_str(dtype))
        if "<image>" not in raw_question:
            raw_question = "<image>\n" + raw_question

    if str(prompt_template or "").strip().lower() in {"universal_v1", "universal"}:
        q = _apply_universal_prompt(raw_question)
    else:
        q = raw_question

    out = model.chat(tokenizer, pixel_values, str(q), generation_config)  # type: ignore[attr-defined]
    pred = str(out)
    if str(prompt_template or "").strip().lower() in {"universal_v1", "universal"}:
        return _postprocess_prediction(pred, question=raw_question)
    return pred
