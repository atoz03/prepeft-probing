from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from prepeft.perturb.run import run_perturb_experiment


def _write_yaml(path: Path, obj: dict) -> None:
    path.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _toy_cfg(*, perturb_type: str, path_rank: int | None = None) -> dict:
    cfg: dict = {
        "exp_name": "test_perturb",
        "seed": 1,
        "device": "cpu",
        "model": {
            "type": "toy",
            "n_layers": 2,
            "d_model": 16,
            "n_heads": 4,
            "d_ff": 32,
            "n_classes": 3,
        },
        "data": {"n_train": 8, "n_eval": 8, "seq_len": 4, "batch_size": 4},
        "perturb": {
            "types": [perturb_type],
            "strength": 0.1,
            "repeats": 2,
            "target_submodule": "qkv",
            "mode": "segmented",
            "segments": [[0, 0]],
        },
    }
    if path_rank is not None:
        cfg["perturb"]["path_rank"] = int(path_rank)
    return cfg


def test_run_perturb_experiment_resume_skips_completed(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    _write_yaml(cfg_path, _toy_cfg(perturb_type="add_noise"))

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    run_perturb_experiment(str(cfg_path), run_dir=run_dir, resume=False)
    metrics_path = run_dir / "metrics.jsonl"
    before = metrics_path.read_text(encoding="utf-8")

    # 二次执行启用 resume：不应重复追加 metrics
    run_perturb_experiment(str(cfg_path), run_dir=run_dir, resume=True)
    after = metrics_path.read_text(encoding="utf-8")

    assert before == after


def test_path_noise_respects_path_rank(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    _write_yaml(cfg_path, _toy_cfg(perturb_type="path_noise", path_rank=8))

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    run_perturb_experiment(str(cfg_path), run_dir=run_dir, resume=False)
    assert (run_dir / "summary.json").exists()


def test_run_perturb_writes_summary_before_long_loop(tmp_path: Path, monkeypatch) -> None:
    """
    防止中途崩溃导致 base 白跑：
    - base_acc 计算完成后，应立即写 summary.json
    """
    cfg_path = tmp_path / "cfg.yaml"
    _write_yaml(cfg_path, _toy_cfg(perturb_type="add_noise"))

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    import prepeft.perturb.run as r  # noqa: PLC0415

    calls = {"n": 0}
    orig = r._eval_acc

    def crashing_eval_acc(model, x, y, batch_size: int):  # noqa: ANN001
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("crash after base")
        return orig(model, x, y, batch_size)

    monkeypatch.setattr(r, "_eval_acc", crashing_eval_acc)

    with pytest.raises(RuntimeError):
        run_perturb_experiment(str(cfg_path), run_dir=run_dir, resume=False)

    sp = run_dir / "summary.json"
    assert sp.exists()
    data = json.loads(sp.read_text(encoding="utf-8"))
    assert "base_acc" in data


def test_try_load_base_from_eval_summary(tmp_path: Path) -> None:
    """
    复用 E0 base 的关键：
    允许从 eval.* 的 summary.json（overall/benches）解析出 base_overall/base_benches。
    """
    import prepeft.perturb.run as r  # noqa: PLC0415

    base_dir = tmp_path / "e0"
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "summary.json").write_text(
        json.dumps(
            {
                "overall": {"acc": 0.5, "n": 10, "n_correct": 5},
                "benches": {
                    "chartqa": {"acc": 0.6},
                    "mmbench": {"acc": 0.4},
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    base_summary, base_overall, base_benches = r._try_load_base_from_summary(base_dir)
    assert isinstance(base_summary, dict)
    assert base_overall == 0.5
    assert base_benches == {"chartqa": 0.6, "mmbench": 0.4}
