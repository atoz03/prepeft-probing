from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def iter_internvl2_qkv_weights(snapshot_dir: str) -> Iterator[tuple[int, str, str, np.ndarray]]:
    """
    直接从 InternVL2 的 `model.safetensors` 读取 ViT 的 attention.qkv.weight，
    并切分出 Q/K/V 三块矩阵（每块形状 [D, D]）。

    约定 key：`vision_model.encoder.layers.{i}.attn.qkv.weight`
    """
    try:
        from safetensors import safe_open
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            '未安装 safetensors。请先执行：cd "code" && "../.venv/bin/python" -m pip install -e "."'
        ) from e

    root = Path(snapshot_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"snapshot_dir 不存在：{root}")

    # 兼容单文件与分片（优先单文件）
    candidates = []
    single = root / "model.safetensors"
    if single.exists():
        candidates = [single]
    else:
        candidates = sorted(root.glob("model-*.safetensors"))
    if not candidates:
        raise FileNotFoundError(f"未找到 safetensors 权重文件：{root}")

    key_prefix = "vision_model.encoder.layers."
    key_suffix = ".attn.qkv.weight"

    for st in candidates:
        with safe_open(str(st), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not (key.startswith(key_prefix) and key.endswith(key_suffix)):
                    continue
                # 解析 layer_idx：vision_model.encoder.layers.<i>.attn.qkv.weight
                mid = key[len(key_prefix) :]
                layer_str = mid.split(".", 1)[0]
                if not layer_str.isdigit():
                    continue
                layer_idx = int(layer_str)

                w = f.get_tensor(key)  # torch.Tensor
                if w.ndim != 2:
                    raise ValueError(f"qkv.weight 维度异常：{key} -> {tuple(w.shape)}")
                out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
                if out_dim % 3 != 0:
                    raise ValueError(f"qkv.weight 形状无法三等分：{key} -> {tuple(w.shape)}")
                d = out_dim // 3
                if d != in_dim:
                    logger.warning("qkv.weight 非方阵切片：%s shape=%s", key, tuple(w.shape))

                # 转成 float32 的 numpy，避免 bf16/half 直接进 numpy 的兼容性问题
                w = w.float().cpu().numpy()
                q = w[0:d, :]
                k = w[d : 2 * d, :]
                v = w[2 * d : 3 * d, :]

                yield layer_idx, "q", f"{key}[q]", q
                yield layer_idx, "k", f"{key}[k]", k
                yield layer_idx, "v", f"{key}[v]", v
