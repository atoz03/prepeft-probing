from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from prepeft.utils.hash import image_ahash_hex, text_hash


@dataclass(frozen=True)
class MixtureRecord:
    example_id: str
    dataset: str
    split: str
    text_hash: str
    image_hash: str | None


def compute_hashes(prompt: str, answer: str, image: Any | None) -> tuple[str, str | None]:
    th = text_hash(f"{prompt}\n{answer}")
    ih = None
    if image is not None:
        try:
            ih = image_ahash_hex(image)
        except Exception:  # noqa: BLE001
            ih = None
    return th, ih
