from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class TargetSpec:
    layer_indices: list[int]
    submodule: str  # qkv（当前 toy 只支持 qkv）


class Perturbation(abc.ABC):
    def __init__(self) -> None:
        self._applied = False
        self._saved: dict[str, Any] = {}

    @abc.abstractmethod
    def apply(self, model: nn.Module, target: TargetSpec, strength: float, seed: int) -> None: ...

    def remove(self, model: nn.Module) -> None:
        # 默认实现：恢复被改写的权重张量
        if not self._applied:
            return
        for name, saved in self._saved.items():
            module = _get_module(model, name)
            if isinstance(saved, torch.Tensor):
                assert isinstance(module, nn.Linear)
                module.weight.data.copy_(saved)
            else:
                # saved 是原 module（用于替换型扰动）
                _set_module(model, name, saved)
        self._saved.clear()
        self._applied = False

    def _save_weight(self, model: nn.Module, module_name: str) -> nn.Linear:
        mod = _get_module(model, module_name)
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"目标模块不是 nn.Linear：{module_name} -> {type(mod)}")
        if module_name not in self._saved:
            self._saved[module_name] = mod.weight.detach().clone()
        return mod

    def _save_module(self, model: nn.Module, module_name: str) -> nn.Module:
        mod = _get_module(model, module_name)
        if module_name not in self._saved:
            self._saved[module_name] = mod
        return mod


def _get_module(root: nn.Module, qualified_name: str) -> nn.Module:
    cur: nn.Module = root
    for p in qualified_name.split("."):
        if p.isdigit():
            cur = cur[int(p)]  # type: ignore[index]
        else:
            cur = getattr(cur, p)
    return cur


def _set_module(root: nn.Module, qualified_name: str, new_module: nn.Module) -> None:
    parts = qualified_name.split(".")
    parent = _get_module(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module  # type: ignore[index]
    else:
        setattr(parent, last, new_module)
