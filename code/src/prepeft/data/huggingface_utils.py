from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class HuggingFaceDownloadSpec:
    """HuggingFace 数据集下载配置（官方 CLI / snapshot_download）。"""

    hf_id: str
    local_dir: str
    revision: str | None = None
    allow_patterns: list[str] | None = None
    confirm: bool = False
    proxy: str | None = None
    method: str = "snapshot"  # snapshot|cli
    max_workers: int | None = None


def _sanitize_dir_name(s: str) -> str:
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


def parse_huggingface_download_spec(
    source_cfg: dict,
    *,
    default_root: Path,
) -> HuggingFaceDownloadSpec | None:
    """
    从单个 source 配置解析 HuggingFace 下载参数。

    推荐写法：
    huggingface:
      id: HuggingFaceM4/ChartQA
      local_dir: /path/to/save   # 可选
      allow_patterns: [...]
      revision: main
      confirm: true
      proxy: http://HOST:PORT
      method: cli
      max_workers: 16
    """
    hf = source_cfg.get("huggingface") or {}
    # 仅在显式提供 huggingface 段（或 hf_download_id）时触发“下载到本地目录”的逻辑。
    # 注意：source_cfg.hf_id 是 datasets.load_dataset 的在线加载 ID，不应默认触发下载。
    hf_id = hf.get("id") or source_cfg.get("hf_download_id")
    if not hf_id:
        return None

    hf_id_s = str(hf_id)
    revision = hf.get("revision")
    revision_s = str(revision) if revision is not None else None
    confirm = bool(hf.get("confirm") if "confirm" in hf else source_cfg.get("hf_confirm", False))
    proxy = hf.get("proxy") or source_cfg.get("hf_proxy")
    proxy_s = str(proxy) if proxy else None
    allow_patterns = _as_list(hf.get("allow_patterns") or source_cfg.get("hf_allow_patterns"))
    method = str(hf.get("method") or source_cfg.get("hf_method") or "snapshot").strip().lower()
    max_workers = hf.get("max_workers", source_cfg.get("hf_max_workers"))
    max_workers_i = int(max_workers) if max_workers is not None else None

    local_dir = hf.get("local_dir") or source_cfg.get("hf_local_dir")
    if local_dir:
        local_dir_s = str(local_dir)
    else:
        if "/" in hf_id_s:
            namespace, name = hf_id_s.split("/", 1)
            local_dir_s = str(
                default_root / f"{_sanitize_dir_name(namespace)}__{_sanitize_dir_name(name)}"
            )
        else:
            local_dir_s = str(default_root / _sanitize_dir_name(hf_id_s))

    return HuggingFaceDownloadSpec(
        hf_id=hf_id_s,
        local_dir=local_dir_s,
        revision=revision_s,
        allow_patterns=allow_patterns,
        confirm=confirm,
        proxy=proxy_s,
        method=method,
        max_workers=max_workers_i,
    )


def ensure_huggingface_dataset_downloaded(spec: HuggingFaceDownloadSpec) -> str:
    """
    确保 HuggingFace 数据集 repo 已下载到本地目录，并返回本地目录。

    安全约束：
    - 若目标目录不存在且 confirm=False：直接报错，避免误触发大规模下载。
    """
    local_dir = Path(spec.local_dir).expanduser()
    if local_dir.exists():
        return str(local_dir)

    if not spec.confirm:
        raise RuntimeError(
            "检测到需要从 HuggingFace 下载数据集，但未显式确认。"
            "请在配置中设置 huggingface.confirm: true（或 hf_confirm: true），再重试。"
            f" hf_id={spec.hf_id} local_dir={local_dir}"
        )

    old_http = os.environ.get("HTTP_PROXY")
    old_https = os.environ.get("HTTPS_PROXY")
    if spec.proxy:
        os.environ["HTTP_PROXY"] = str(spec.proxy)
        os.environ["HTTPS_PROXY"] = str(spec.proxy)

    try:
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        method = (spec.method or "snapshot").lower()
        if method == "cli":
            cmd = [
                "huggingface-cli",
                "download",
                "--repo-type",
                "dataset",
                "--local-dir",
                str(local_dir),
            ]
            if spec.revision:
                cmd += ["--revision", str(spec.revision)]
            if spec.allow_patterns:
                cmd += ["--include", *[str(x) for x in spec.allow_patterns]]
            if spec.max_workers:
                cmd += ["--max-workers", str(int(spec.max_workers))]
            cmd += [str(spec.hf_id)]
            subprocess.run(cmd, check=True)
            return str(local_dir)

        try:
            from huggingface_hub import snapshot_download
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("未安装 huggingface_hub。请先安装相关依赖。") from e

        path = snapshot_download(
            repo_id=str(spec.hf_id),
            repo_type="dataset",
            local_dir=str(local_dir),
            allow_patterns=spec.allow_patterns,
            revision=spec.revision,
        )
        return str(Path(path))
    finally:
        if spec.proxy:
            if old_http is None:
                os.environ.pop("HTTP_PROXY", None)
            else:
                os.environ["HTTP_PROXY"] = old_http
            if old_https is None:
                os.environ.pop("HTTPS_PROXY", None)
            else:
                os.environ["HTTPS_PROXY"] = old_https
