from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InternVL2Config:
    snapshot_dir: str
    device: str = "cpu"  # cpu / mps / cuda
    dtype: str = "bfloat16"  # bfloat16/float16/float32
    max_num_tiles: int = 12
    image_size: int = 448


def _dtype_from_str(s: str) -> torch.dtype:
    s = s.lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"不支持的 dtype：{s}")


class InternVL2Chat:
    def __init__(self, cfg: InternVL2Config) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = _dtype_from_str(cfg.dtype)

        try:
            from transformers import AutoModel, AutoTokenizer
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "未安装 transformers 相关依赖。请先执行："
                'cd "code" && "../.venv/bin/python" -m pip install -e ".[internvl2]"'
            ) from e

        path = str(Path(cfg.snapshot_dir).expanduser().resolve())
        self.model = AutoModel.from_pretrained(
            path,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            trust_remote_code=True,
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)

        self.model.to(self.device)

        # 复用官方 README 的预处理（避免依赖其外部脚本）
        from prepeft.eval.internvl2_preprocess import load_image_from_pil

        self._load_image = load_image_from_pil

    @torch.no_grad()
    def chat(self, image: Any | None, question: str, max_new_tokens: int = 128) -> str:
        generation_config = {"max_new_tokens": int(max_new_tokens), "do_sample": False}
        pixel_values = None
        if image is not None:
            pixel_values = self._load_image(
                image,
                input_size=self.cfg.image_size,
                max_num=self.cfg.max_num_tiles,
            )
            pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
            # InternVL2 约定：图像问答需要包含 <image> token
            if "<image>" not in question:
                question = "<image>\n" + question

        out = self.model.chat(self.tokenizer, pixel_values, question, generation_config)  # type: ignore[attr-defined]
        return str(out)
