from __future__ import annotations

import base64
import io
import os
from typing import Any


def to_pil_image(obj: Any | None) -> Any | None:
    """
    尝试把 datasets 里的各种 image 表达形式转成 PIL.Image.Image。

    支持：
    - 已是 PIL.Image.Image：原样返回
    - bytes：按图片二进制读取
    - base64 字符串（常见 /9j... 或 iVBOR...）：解码后读取
    - dict（datasets Image feature 的某些形态）：尽力取出 bytes/path

    说明：
    - 评测数据中可能存在损坏图片/非图片字节，为保证全量评测不中断，解码失败时返回 None。
    """
    if obj is None:
        return None

    # 避免硬依赖 PIL，在需要时再 import
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001
        return obj

    if isinstance(obj, Image.Image):
        return obj

    if isinstance(obj, (bytes, bytearray)):
        try:
            return Image.open(io.BytesIO(bytes(obj))).convert("RGB")
        except Exception:  # noqa: BLE001
            return None

    if isinstance(obj, str):
        s = obj.strip()
        # data URL
        if s.startswith("data:image"):
            s = s.split(",", 1)[-1]
        # base64 常见前缀
        if (
            s.startswith("/9j")
            or s.startswith("iVBOR")
            or s.startswith("R0lGOD")
            or s.startswith("UklGR")
        ):
            try:
                raw = base64.b64decode(s)
            except Exception:  # noqa: BLE001
                return None
            try:
                return Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:  # noqa: BLE001
                return None
        # 本地文件路径：允许直接打开（避免隐式网络请求）
        if not s.startswith("http") and os.path.exists(s):
            try:
                return Image.open(s).convert("RGB")
            except Exception:  # noqa: BLE001
                return None
        # 其它情况（URL/不存在的路径）：返回 None 以避免隐式网络请求
        return None

    if isinstance(obj, dict):
        # datasets Image 有时会是 {'bytes':..., 'path':...}
        b = obj.get("bytes")
        if b is not None:
            return to_pil_image(b)
        p = obj.get("path")
        if isinstance(p, str):
            try:
                return Image.open(p).convert("RGB")
            except Exception:  # noqa: BLE001
                return None

    return None
