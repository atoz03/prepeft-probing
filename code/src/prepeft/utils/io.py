from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)  # type: ignore[arg-type]
        else:
            out[k] = v
    return out


def load_yaml_with_inherits(path: str) -> dict[str, Any]:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    inherits = data.pop("inherits", None)
    if not inherits:
        return data
    base_path = (p.parent / inherits).resolve()
    base = load_yaml_with_inherits(str(base_path))
    return _deep_merge(base, data)


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: Path
    artifacts_dir: Path
    plots_dir: Path
    tables_dir: Path


def ensure_run_dir(exp_name: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d/%H%M%S")
    run_dir = Path("runs") / ts / exp_name.replace(".", "_")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir.resolve()


def ensure_artifacts(run_dir: Path) -> RunArtifacts:
    artifacts_dir = run_dir / "artifacts"
    plots_dir = artifacts_dir / "plots"
    tables_dir = artifacts_dir / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    return RunArtifacts(
        run_dir=run_dir, artifacts_dir=artifacts_dir, plots_dir=plots_dir, tables_dir=tables_dir
    )


def write_config_snapshot(run_dir: Path, config: dict[str, Any]) -> None:
    out = run_dir / "config_resolved.yaml"
    out.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
