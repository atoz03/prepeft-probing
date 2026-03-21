from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


_QWEN_QKV_KEY_RE = re.compile(
    r"^(?:.*\.)?(?:model\.)?visual\.blocks\.(?P<layer>\d+)\.attn\.qkv\.weight$"
)


def iter_qwen25vl_qkv_weights(snapshot_dir: str) -> Iterator[tuple[int, str, str, np.ndarray]]:
    """
    直接从 Qwen2.5-VL 的 safetensors 权重读取视觉 ViT 的 fused qkv 权重并切分 Q/K/V。

    兼容常见 key：
    - model.visual.blocks.<i>.attn.qkv.weight
    - visual.blocks.<i>.attn.qkv.weight
    """
    try:
        from safetensors import safe_open
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            '未安装 safetensors。请先执行：cd "code" && python -m pip install -e ".[dev]"'
        ) from e

    root = Path(snapshot_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"snapshot_dir 不存在：{root}")

    candidates: list[Path]
    single = root / "model.safetensors"
    if single.exists():
        candidates = [single]
    else:
        candidates = sorted(root.glob("model-*.safetensors"))
    if not candidates:
        raise FileNotFoundError(f"未找到 safetensors 权重文件：{root}")

    for st in candidates:
        with safe_open(str(st), framework="pt", device="cpu") as f:
            for key in f.keys():
                m = _QWEN_QKV_KEY_RE.match(key)
                if m is None:
                    continue
                layer_idx = int(m.group("layer"))
                w = f.get_tensor(key)
                if w.ndim != 2:
                    raise ValueError(f"qkv.weight 维度异常：{key} -> {tuple(w.shape)}")
                out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
                if out_dim % 3 != 0:
                    raise ValueError(f"qkv.weight 形状无法三等分：{key} -> {tuple(w.shape)}")
                d = out_dim // 3
                if d != in_dim:
                    logger.warning("qkv.weight 非方阵切片：%s shape=%s", key, tuple(w.shape))

                w_np = w.float().cpu().numpy()
                q = w_np[0:d, :]
                k = w_np[d : 2 * d, :]
                v = w_np[2 * d : 3 * d, :]

                yield layer_idx, "q", f"{key}[q]", q
                yield layer_idx, "k", f"{key}[k]", k
                yield layer_idx, "v", f"{key}[v]", v
