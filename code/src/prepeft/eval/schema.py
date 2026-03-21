from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalExample:
    bench: str
    example_id: str
    question: str
    answer: str
    image: Any | None = None  # 通常是 PIL.Image.Image；避免硬依赖
    meta: dict[str, Any] | None = None


@dataclass(frozen=True)
class EvalResult:
    bench: str
    example_id: str
    prediction: str
    answer: str
    correct: bool
    meta: dict[str, Any] | None = None
