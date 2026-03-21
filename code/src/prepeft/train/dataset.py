from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import Dataset

from prepeft.data.schema import TrainExample


@dataclass(frozen=True)
class JsonlDatasetConfig:
    path: str


class JsonlMixtureDataset(Dataset[TrainExample]):
    """
    简单的 JSONL 数据集实现：
    - 默认一次性读入内存（27k 量级可接受）
    - 每行必须能解析为 TrainExample schema
    """

    def __init__(self, path: str, limit: int | None = None) -> None:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"mixture.jsonl 不存在：{p}")
        lines = p.read_text(encoding="utf-8").splitlines()
        if limit is not None:
            lines = lines[: int(limit)]
        self._lines = lines

    def __len__(self) -> int:  # noqa: D401
        return len(self._lines)

    def __getitem__(self, idx: int) -> TrainExample:
        obj = json.loads(self._lines[int(idx)])
        return TrainExample.from_json(obj)
