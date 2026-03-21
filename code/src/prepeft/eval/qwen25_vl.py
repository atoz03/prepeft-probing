from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from packaging.version import Version


def _dtype_from_str(s: str) -> torch.dtype:
    s = str(s).lower()
    if s in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if s in {"fp16", "float16", "half"}:
        return torch.float16
    if s in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"不支持的 dtype：{s!r}（支持：bfloat16/float16/float32）")


def _require_transformers(min_version: str = "4.41.2") -> None:
    """
    Qwen2.5-VL 的官方权重配置标注 transformers_version=4.41.2；
    低版本通常缺少对应 model_type/架构映射，无法正常加载。
    """
    try:
        import transformers  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 transformers 相关依赖。请先执行：\n"
            'cd "code" && python -m pip install -e ".[bench,qwen25vl]"'
        ) from e

    if Version(str(transformers.__version__)) < Version(str(min_version)):
        raise RuntimeError(
            f"transformers 版本过低：当前={transformers.__version__}，要求>={min_version}。\n"
            "请升级依赖后再运行，例如：\n"
            'cd "code" && python -m pip install -e ".[bench,internvl2,qwen25vl]"'
        )


@dataclass(frozen=True)
class Qwen25VLConfig:
    snapshot_dir: str
    device: str = "cuda"  # cpu / mps / cuda
    dtype: str = "bfloat16"  # bfloat16/float16/float32
    answer_only: bool = True  # 评测时尽量只输出答案，避免多余解释影响 exact_match
    use_fast: bool = False  # 强制固定 processor 版本，避免 transformers 默认行为变化


class Qwen25VLChat:
    """
    Qwen2.5-VL 的最小推理封装：
    - 输入：PIL.Image 或 None + question
    - 输出：模型生成文本（尽量裁掉 prompt，仅返回 assistant 回复）
    """

    def __init__(self, cfg: Qwen25VLConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = _dtype_from_str(cfg.dtype)

        _require_transformers()
        import transformers  # noqa: PLC0415

        processor_cls = transformers.AutoProcessor
        model_cls = getattr(
            transformers,
            "Qwen2_5_VLForConditionalGeneration",
            transformers.AutoModelForVision2Seq,
        )

        path = str(Path(cfg.snapshot_dir).expanduser().resolve())
        # transformers 新版本默认可能启用 fast processor（会提示 breaking change）。
        # 为了结果可复现，默认强制 use_fast=False；如需对齐新行为可在配置中显式打开。
        try:
            self.processor = processor_cls.from_pretrained(
                path, trust_remote_code=False, use_fast=bool(cfg.use_fast)
            )
        except TypeError:
            self.processor = processor_cls.from_pretrained(path, trust_remote_code=False)
        self.model = model_cls.from_pretrained(
            path,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        ).eval()
        self.model.to(self.device)

        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            tok = transformers.AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        self._tokenizer = tok

    @torch.no_grad()
    def chat(self, image: Any | None, question: str, max_new_tokens: int = 128) -> str:
        q = str(question)
        if self.cfg.answer_only:
            q = q.rstrip() + "\n请只输出最终答案，不要输出解释或多余内容。"

        content: list[dict[str, Any]] = []
        images = None
        if image is not None:
            content.append({"type": "image", "image": image})
            images = [image]
        content.append({"type": "text", "text": q})

        messages = [{"role": "user", "content": content}]

        if hasattr(self.processor, "apply_chat_template"):
            prompt = self.processor.apply_chat_template(  # type: ignore[attr-defined]
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = self._tokenizer.apply_chat_template(  # type: ignore[attr-defined]
                messages, tokenize=False, add_generation_prompt=True
            )

        inputs = self.processor(text=[prompt], images=images, return_tensors="pt", padding=True)
        for k, v in list(inputs.items()):
            if hasattr(v, "to"):
                inputs[k] = v.to(self.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
        )

        input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        new_ids = generated_ids[:, input_len:] if input_len > 0 else generated_ids
        text = self._tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
        return str(text).strip()
