from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from prepeft.eval.runner import run_eval_tasks
from prepeft.eval.tasks import build_eval_tasks
from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)
from prepeft.utils.trainable_state import apply_trainable_state, load_trainable_state

logger = logging.getLogger(__name__)


def _require_int(v: Any, name: str) -> int:
    try:
        return int(v)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{name} 需要是整数，但得到：{v!r}") from e


def run_eval_from_trainable_state(config_path: str, run_dir: Path, *, resume: bool = False) -> None:
    """
    eval.from_trainable_state：从 trainable_state.pt / trainable_states/layerX_repeatY.pt 直接评测。

    用途：
    - 逐层 PEFT 训练落盘 trainable_state 后，可以“只换评测口径不重训”。
    - 支持 InternVL2 与 Qwen2.5-VL（与 eval.run2 对齐）。

    配置约定（推荐写进 YAML，保证可复现）：
    - model: {type, snapshot_dir, device, dtype, ...}
    - eval: 复用 eval.run2 的配置
    - eval_from_trainable_state:
        trainable_state_path: ".../layer7_repeat0.pt"
        method: lora|vera|ia3|layernorm|partial
        layer: 7
        target_submodule: qkv|q|k|v
        lora_r/lora_alpha/lora_dropout/vera_r/train_lm_head
        strict_load: true|false
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    e_cfg = dict(cfg["eval"])
    tasks = build_eval_tasks(e_cfg)

    m_cfg = dict(cfg["model"])
    model_type = str(m_cfg.get("type", "")).strip().lower()

    f_cfg = dict(cfg.get("eval_from_trainable_state", cfg.get("from_trainable_state", {})))
    ts_path = f_cfg.get("trainable_state_path", f_cfg.get("trainable_state", None))
    if ts_path is None:
        raise ValueError(
            "缺少 eval_from_trainable_state.trainable_state_path（或 trainable_state）"
        )
    trainable_state_path = Path(str(ts_path)).expanduser().resolve()

    method = str(f_cfg.get("method", "")).strip().lower()
    if not method:
        raise ValueError("缺少 eval_from_trainable_state.method")
    layer_idx = _require_int(f_cfg.get("layer", f_cfg.get("layer_idx", None)), "layer")

    target_submodule = str(f_cfg.get("target_submodule", "qkv")).strip().lower()
    lora_r = _require_int(f_cfg.get("lora_r", 32), "lora_r")
    lora_alpha = _require_int(f_cfg.get("lora_alpha", 256), "lora_alpha")
    lora_dropout = float(f_cfg.get("lora_dropout", 0.05))
    vera_r = _require_int(f_cfg.get("vera_r", 256), "vera_r")
    train_lm_head = bool(f_cfg.get("train_lm_head", False))
    strict_load = bool(f_cfg.get("strict_load", True))

    device = str(m_cfg.get("device", "cuda"))
    dtype = str(m_cfg.get("dtype", "bfloat16"))

    # 重要：避免在 import 时强制依赖 transformers / qwen25vl extras
    chat_fn: Callable[[Any | None, str, int], str]
    model: torch.nn.Module
    n_layers: int

    if model_type == "internvl2_hf":
        from prepeft.eval.internvl2 import InternVL2Chat, InternVL2Config  # noqa: PLC0415
        from prepeft.peft.internvl2 import (  # noqa: PLC0415
            InternVL2LayerPatch,
            internvl2_num_vision_layers,
        )

        chat = InternVL2Chat(
            InternVL2Config(
                snapshot_dir=str(m_cfg["snapshot_dir"]),
                device=device,
                dtype=dtype,
                max_num_tiles=int(m_cfg.get("max_num_tiles", 12)),
                image_size=int(m_cfg.get("image_size", 448)),
            )
        )
        model = chat.model
        chat_fn = lambda image, question, max_tokens: chat.chat(  # noqa: E731
            image, question, max_new_tokens=int(max_tokens)
        )
        n_layers = int(internvl2_num_vision_layers(model))

        if not (0 <= layer_idx < n_layers):
            raise ValueError(f"layer 越界：{layer_idx}（有效范围 0-{n_layers - 1}）")

        patch = InternVL2LayerPatch(
            layer_idx=int(layer_idx),
            method=method,
            target_submodule=target_submodule,
            lora_r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            vera_r=int(vera_r),
            seed=int(cfg.get("seed", 1234)),
            train_lm_head=bool(train_lm_head),
        )
        patch.apply(model)

    elif model_type in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
        from prepeft.eval.qwen25_vl import Qwen25VLChat, Qwen25VLConfig  # noqa: PLC0415
        from prepeft.peft.qwen25vl import (  # noqa: PLC0415
            Qwen25VLLayerPatch,
            qwen25vl_num_vision_layers,
        )

        chat = Qwen25VLChat(
            Qwen25VLConfig(
                snapshot_dir=str(m_cfg["snapshot_dir"]),
                device=device,
                dtype=dtype,
                answer_only=bool(m_cfg.get("answer_only", True)),
                use_fast=bool(m_cfg.get("use_fast", False)),
            )
        )
        model = chat.model
        chat_fn = lambda image, question, max_tokens: chat.chat(  # noqa: E731
            image, question, max_new_tokens=int(max_tokens)
        )
        n_layers = int(qwen25vl_num_vision_layers(model))

        if not (0 <= layer_idx < n_layers):
            raise ValueError(f"layer 越界：{layer_idx}（有效范围 0-{n_layers - 1}）")

        patch = Qwen25VLLayerPatch(
            layer_idx=int(layer_idx),
            method=method,
            target_submodule=target_submodule,
            lora_r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            vera_r=int(vera_r),
            seed=int(cfg.get("seed", 1234)),
            train_lm_head=bool(train_lm_head),
        )
        patch.apply(model)

    else:
        raise ValueError(f"未知 model.type：{model_type!r}（支持：internvl2_hf / qwen25_vl_hf）")

    # 加载并写回参数
    state = load_trainable_state(trainable_state_path)
    apply_trainable_state(model, state, strict=strict_load)

    metrics_path = run_dir / "metrics.jsonl"
    resume_enabled = bool(resume) or bool(e_cfg.get("resume", False))
    repeats = int(e_cfg.get("repeats", 1))
    base_seed = int(cfg.get("seed", 1234))

    runs: list[dict[str, Any]] = []
    for r in range(repeats):
        summary_r = run_eval_tasks(
            chat_fn=chat_fn,
            tasks=tasks,
            metrics_path=metrics_path,
            save_predictions_csv=str(
                artifacts.tables_dir
                / ("eval_predictions.csv" if repeats == 1 else f"eval_predictions_r{r}.csv")
            )
            if (repeats == 1) or bool(e_cfg.get("save_predictions", False))
            else None,
            record_extra={"repeat": r, "seed": base_seed + 1000 * r},
            resume_from_metrics_path=metrics_path if resume_enabled else None,
            resume_repeat=r if resume_enabled else None,
        )
        runs.append(summary_r)

    if repeats == 1:
        out = runs[0]
        out["meta"] = {
            "model_type": model_type,
            "trainable_state_path": str(trainable_state_path),
            "method": method,
            "layer": int(layer_idx),
            "target_submodule": target_submodule,
            "strict_load": bool(strict_load),
        }
        write_json(run_dir / "summary.json", out)
        logger.info("评测完成：overall_acc=%.4f run_dir=%s", float(out["overall"]["acc"]), run_dir)
        return

    from prepeft.utils.stats import iqr, median  # noqa: PLC0415

    benches = set()
    for r in runs:
        benches.update(r.get("benches", {}).keys())

    agg: dict[str, Any] = {"overall": {}, "benches": {}, "repeats": repeats, "runs": runs}
    overall_accs = [float(r["overall"]["acc"]) for r in runs]
    agg["overall"] = {
        "acc_median": median(overall_accs),
        "acc_iqr": iqr(overall_accs),
        "acc_runs": overall_accs,
        "n_runs": [int(r["overall"]["n"]) for r in runs],
    }
    for b in sorted(benches):
        accs = [float(r["benches"][b]["acc"]) for r in runs if b in r.get("benches", {})]
        agg["benches"][b] = {"acc_median": median(accs), "acc_iqr": iqr(accs), "acc_runs": accs}

    agg["meta"] = {
        "model_type": model_type,
        "trainable_state_path": str(trainable_state_path),
        "method": method,
        "layer": int(layer_idx),
        "target_submodule": target_submodule,
        "strict_load": bool(strict_load),
    }
    write_json(run_dir / "summary.json", agg)
    logger.info(
        "评测完成：overall_acc_median=%.4f run_dir=%s",
        float(agg["overall"]["acc_median"]),
        run_dir,
    )
