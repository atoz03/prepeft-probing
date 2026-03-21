from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from typing import Any


def normalize_text_for_hash(text: str) -> str:
    # 仅做最基本的规范化：去首尾空白、压缩空白、转小写
    parts = str(text).strip().split()
    return " ".join(parts).lower()


def sha256_hex(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def text_hash(text: str) -> str:
    return sha256_hex(normalize_text_for_hash(text).encode("utf-8"))


def _to_pil_image(obj: Any):
    try:
        from PIL import Image
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 pillow。请先执行："
            'cd "code" && "../.venv/bin/python" -m pip install -e ".[bench]"'
        ) from e

    if obj is None:
        raise ValueError("image 为空")
    if isinstance(obj, Image.Image):
        return obj
    if isinstance(obj, bytes):
        import io

        return Image.open(io.BytesIO(obj)).convert("RGB")
    if isinstance(obj, str):
        # 支持 base64（不带 data: 前缀）与本地路径
        s = obj.strip()
        if len(s) > 100 and all(c.isalnum() or c in "+/=\n\r" for c in s):
            try:
                raw = base64.b64decode(s)
                import io

                return Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:  # noqa: BLE001
                pass
        return Image.open(s).convert("RGB")
    raise TypeError(f"不支持的 image 类型：{type(obj)}")


def image_ahash_hex(image: Any, hash_size: int = 8) -> str:
    """
    平均哈希（aHash），用于快速去重/泄漏粗筛。
    - 输出为 16 进制字符串（长度约为 hash_size^2 / 4）
    """
    img = _to_pil_image(image)
    img = img.convert("L").resize((hash_size, hash_size))
    pixels = list(img.getdata())
    mean = sum(pixels) / max(len(pixels), 1)
    bits = 0
    for p in pixels:
        bits = (bits << 1) | (1 if p >= mean else 0)
    n_bits = hash_size * hash_size
    n_hex = (n_bits + 3) // 4
    return f"{bits:0{n_hex}x}"


@dataclass(frozen=True)
class ImageRef:
    """
    统一表示训练样本中的图像来源。
    - path：本地路径
    - b64：base64 字符串（不带 data: 前缀）
    """

    path: str | None = None
    b64: str | None = None

    def to_json(self) -> dict[str, str]:
        if self.path is not None:
            return {"path": self.path}
        if self.b64 is not None:
            return {"b64": self.b64}
        raise ValueError("ImageRef 为空")

    @staticmethod
    def from_json(obj: dict[str, Any]) -> ImageRef:
        if "path" in obj and obj["path"]:
            return ImageRef(path=str(obj["path"]))
        if "b64" in obj and obj["b64"]:
            return ImageRef(b64=str(obj["b64"]))
        raise ValueError("无法解析 ImageRef")

    def load_bytes(self) -> bytes:
        if self.path is not None:
            return open(self.path, "rb").read()
        if self.b64 is not None:
            return base64.b64decode(self.b64)
        raise ValueError("ImageRef 为空")
