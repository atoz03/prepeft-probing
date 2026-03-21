from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from prepeft.utils.hash import ImageRef


@dataclass(frozen=True)
class TrainExample:
    """
    训练样本统一 schema（与 `实验实现计划.md` 第 3.1 节对齐）。
    """

    example_id: str
    dataset: str
    split: str
    image: ImageRef
    prompt: str
    answer: str
    meta: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "dataset": self.dataset,
            "split": self.split,
            "image": self.image.to_json(),
            "prompt": self.prompt,
            "answer": self.answer,
            "meta": self.meta or {},
        }

    @staticmethod
    def from_json(obj: dict[str, Any]) -> TrainExample:
        return TrainExample(
            example_id=str(obj.get("id", "")),
            dataset=str(obj.get("dataset", "")),
            split=str(obj.get("split", "")),
            image=ImageRef.from_json(obj["image"]),
            prompt=str(obj.get("prompt", "")),
            answer=str(obj.get("answer", "")),
            meta=dict(obj.get("meta") or {}),
        )
