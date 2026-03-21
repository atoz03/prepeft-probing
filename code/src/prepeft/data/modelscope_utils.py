from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ModelScopeDownloadSpec:
    """ModelScope 数据集下载配置（用于“按需下载”落盘到本地）。"""

    ms_id: str
    local_dir: str
    revision: str = "master"
    allow_patterns: list[str] | None = None
    confirm: bool = False


def _sanitize_dir_name(s: str) -> str:
    """
    将任意字符串转成安全的目录名：
    - 只保留字母数字、点、下划线、短横线
    - 其余字符统一替换为下划线
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s).strip())


def _as_list(v: object | None) -> list[str] | None:
    if v is None:
        return None
    if isinstance(v, str):
        return [v]
    if isinstance(v, Iterable):
        out: list[str] = []
        for x in v:
            if x is None:
                continue
            out.append(str(x))
        return out
    return [str(v)]


def parse_modelscope_download_spec(
    source_cfg: dict,
    *,
    default_root: Path,
) -> ModelScopeDownloadSpec | None:
    """
    从单个 source 配置解析 ModelScope 下载参数。

    支持两种写法（推荐嵌套写法）：

    1) 扁平写法：
       - ms_id: swift/ScienceQA
       - ms_local_dir: /path/to/save
       - ms_allow_patterns: [...]
       - ms_revision: master
       - ms_confirm: true

    2) 嵌套写法：
       modelscope:
         id: swift/ScienceQA
         local_dir: /path/to/save   # 可选
         allow_patterns: [...]
         revision: master
         confirm: true
    """
    ms = source_cfg.get("modelscope") or {}
    ms_id = ms.get("id") or source_cfg.get("ms_id")
    if not ms_id:
        return None

    ms_id_s = str(ms_id)
    revision = str(ms.get("revision") or source_cfg.get("ms_revision") or "master")
    confirm = bool(ms.get("confirm") if "confirm" in ms else source_cfg.get("ms_confirm", False))
    allow_patterns = _as_list(ms.get("allow_patterns") or source_cfg.get("ms_allow_patterns"))

    local_dir = ms.get("local_dir") or source_cfg.get("ms_local_dir")
    if local_dir:
        local_dir_s = str(local_dir)
    else:
        # 默认：落到 default_root/<namespace>__<name>
        if "/" in ms_id_s:
            namespace, name = ms_id_s.split("/", 1)
            local_dir_s = str(
                default_root / f"{_sanitize_dir_name(namespace)}__{_sanitize_dir_name(name)}"
            )
        else:
            local_dir_s = str(default_root / _sanitize_dir_name(ms_id_s))

    return ModelScopeDownloadSpec(
        ms_id=ms_id_s,
        local_dir=local_dir_s,
        revision=revision,
        allow_patterns=allow_patterns,
        confirm=confirm,
    )


def ensure_modelscope_dataset_downloaded(spec: ModelScopeDownloadSpec) -> str:
    """
    确保 ModelScope 数据集已下载到本地目录，并返回本地目录。

    安全约束：
    - 若目标目录不存在且 confirm=False：直接报错，避免误触发大规模下载。
    """
    local_dir = Path(spec.local_dir).expanduser()
    if local_dir.exists():
        return str(local_dir)

    if not spec.confirm:
        raise RuntimeError(
            "检测到需要从 ModelScope 下载数据集，但未显式确认。"
            "请在配置中设置 modelscope.confirm: true（或 ms_confirm: true），再重试。"
            f" ms_id={spec.ms_id} local_dir={local_dir}"
        )

    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 modelscope 或无法导入 snapshot_download。请先安装 modelscope 相关依赖。"
        ) from e

    local_dir.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        model_id=str(spec.ms_id),
        revision=str(spec.revision),
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=spec.allow_patterns,
    )
    return str(Path(path))
