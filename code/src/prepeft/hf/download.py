from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)


def download_hf_snapshot(
    repo_id: str,
    run_dir: Path,
    revision: str | None = None,
    local_dir: str | None = None,
) -> dict[str, Any]:
    """
    从 Hugging Face 下载仓库快照（权重/配置等），并记录到 run_dir。

    注意：该函数仅负责“下载与落盘记录”，不保证模型可直接在本机推理（可能需要 GPU/额外依赖）。
    """
    try:
        from huggingface_hub import snapshot_download
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "未安装 huggingface-hub，请先执行："
            'cd "code" && "../.venv/bin/python" -m pip install -e ".[hf]"'
        ) from e

    artifacts = ensure_artifacts(run_dir)

    if local_dir is None:
        # 默认缓存到仓库内（便于离线复现），但不纳入 git（见 .gitignore）
        local_dir = str(Path(".hf_cache") / repo_id.replace("/", "__"))

    local_dir_path = Path(local_dir).expanduser().resolve()
    local_dir_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        "开始下载 Hugging Face 模型：repo_id=%s revision=%s", repo_id, revision or "(default)"
    )
    snapshot_path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir_path),
        local_dir_use_symlinks=False,
    )
    snapshot_path = str(Path(snapshot_path).resolve())

    # 写入 run 记录
    summary = {
        "repo_id": repo_id,
        "revision": revision,
        "local_dir": str(local_dir_path),
        "snapshot_path": snapshot_path,
    }
    write_json(run_dir / "summary.json", summary)

    # 同时把 snapshot_path 写到 artifacts 里，方便后续人工查找
    (artifacts.artifacts_dir / "hf_snapshot_path.txt").write_text(
        snapshot_path + "\n", encoding="utf-8"
    )

    logger.info("下载完成：%s", snapshot_path)
    return summary


def run_hf_download(config_path: str, run_dir: Path) -> None:
    """
    使用 YAML 配置驱动下载，便于可追踪与批量化。
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    hf = cfg["hf"]
    download_hf_snapshot(
        repo_id=str(hf["repo_id"]),
        revision=hf.get("revision"),
        local_dir=hf.get("local_dir"),
        run_dir=run_dir,
    )
