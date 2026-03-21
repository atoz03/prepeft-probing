from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from prepeft.eval.chat_factory import build_chat_fn_from_model_cfg
from prepeft.eval.runner import EvalTask, run_eval_tasks
from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)
from prepeft.utils.trainable_state import apply_trainable_state, load_trainable_state

logger = logging.getLogger(__name__)


def _pick_task_from_cfg(cfg: dict[str, Any], *, bench: str) -> EvalTask:
    e = cfg["eval"]
    bench_l = str(bench).lower()

    if "benches" in e:
        for item in list(e["benches"]):
            if str(item.get("bench", "")).lower() != bench_l:
                continue
            return EvalTask(
                bench=bench_l,
                hf_id=str(item["hf_id"]) if item.get("hf_id") is not None else None,
                local_dir=str(item["local_dir"]) if item.get("local_dir") is not None else None,
                cache_dir=str(item["cache_dir"]) if item.get("cache_dir") is not None else None,
                split=str(item.get("split", "test")),
                subset=item.get("subset"),
                streaming=bool(item.get("streaming", False)),
                limit=int(item["limit"]) if item.get("limit") is not None else None,
                limit_examples=int(item["limit_examples"])
                if item.get("limit_examples") is not None
                else None,
                max_new_tokens=int(item.get("max_new_tokens", 64)),
            )
    raise ValueError(f"配置中未找到 bench={bench_l}（请检查 eval.benches）")


def run_eval_worker2(
    *,
    config_path: str,
    run_dir: Path,
    bench: str,
    repeat: int,
    seed: int,
    num_shards: int = 1,
    shard_index: int = 0,
    total: int | None = None,
    resume: bool = False,
) -> None:
    """
    单个 worker：只跑一个 bench（可按行分片），用于多卡数据并行。
    - 支持 InternVL2 / Qwen2.5-VL
    """
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    ensure_artifacts(run_dir)

    task = _pick_task_from_cfg(cfg, bench=bench)
    task = EvalTask(
        **{**task.__dict__, "num_shards": int(num_shards), "shard_index": int(shard_index)}
    )

    # 支持“从 trainable_state 评测”的并行 worker：
    # - eval.parallel2 + eval.worker2 本来只支持 base/ckpt
    # - 若配置里带 eval_from_trainable_state，则在 worker 内注入 PEFT 并加载 trainable_state
    f_cfg = dict(cfg.get("eval_from_trainable_state", cfg.get("from_trainable_state", {})) or {})
    if f_cfg:
        m_cfg = dict(cfg["model"])
        model_type = str(m_cfg.get("type", "")).strip().lower()

        ts_path = f_cfg.get("trainable_state_path", f_cfg.get("trainable_state", None))
        if ts_path is None:
            raise ValueError(
                "缺少 eval_from_trainable_state.trainable_state_path（或 trainable_state）"
            )
        ts_path = str(ts_path)

        method = str(f_cfg.get("method", "")).strip().lower()
        if not method:
            raise ValueError("缺少 eval_from_trainable_state.method")
        layer_idx = int(f_cfg.get("layer", f_cfg.get("layer_idx", None)))
        target_submodule = str(f_cfg.get("target_submodule", "qkv")).strip().lower()
        lora_r = int(f_cfg.get("lora_r", 32))
        lora_alpha = int(f_cfg.get("lora_alpha", 256))
        lora_dropout = float(f_cfg.get("lora_dropout", 0.05))
        vera_r = int(f_cfg.get("vera_r", 32))
        train_lm_head = bool(f_cfg.get("train_lm_head", False))
        strict_load = bool(f_cfg.get("strict_load", True))

        if model_type == "internvl2_hf":
            from prepeft.eval.internvl2 import InternVL2Chat, InternVL2Config  # noqa: PLC0415
            from prepeft.peft.internvl2 import (  # noqa: PLC0415
                InternVL2LayerPatch,
                internvl2_num_vision_layers,
            )

            chat = InternVL2Chat(
                InternVL2Config(
                    snapshot_dir=str(m_cfg["snapshot_dir"]),
                    device=str(m_cfg.get("device", "cuda")),
                    dtype=str(m_cfg.get("dtype", "bfloat16")),
                    max_num_tiles=int(m_cfg.get("max_num_tiles", 12)),
                    image_size=int(m_cfg.get("image_size", 448)),
                )
            )
            model = chat.model
            n_layers = int(internvl2_num_vision_layers(model))
            if not (0 <= int(layer_idx) < n_layers):
                raise ValueError(f"layer 越界：{layer_idx}（有效范围 0-{n_layers - 1}）")

            patch = InternVL2LayerPatch(
                layer_idx=int(layer_idx),
                method=str(method),
                target_submodule=str(target_submodule),
                lora_r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                vera_r=int(vera_r),
                seed=int(cfg.get("seed", 1234)),
                train_lm_head=bool(train_lm_head),
            )
            patch.apply(model)

            state = load_trainable_state(Path(ts_path).expanduser().resolve())
            apply_trainable_state(model, state, strict=bool(strict_load))

            chat_fn = lambda image, question, max_tokens: chat.chat(  # noqa: E731
                image, question, max_new_tokens=int(max_tokens)
            )

        elif model_type in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
            from prepeft.eval.qwen25_vl import Qwen25VLChat, Qwen25VLConfig  # noqa: PLC0415
            from prepeft.peft.qwen25vl import (  # noqa: PLC0415
                Qwen25VLLayerPatch,
                qwen25vl_num_vision_layers,
            )

            chat = Qwen25VLChat(
                Qwen25VLConfig(
                    snapshot_dir=str(m_cfg["snapshot_dir"]),
                    device=str(m_cfg.get("device", "cuda")),
                    dtype=str(m_cfg.get("dtype", "bfloat16")),
                    answer_only=bool(m_cfg.get("answer_only", True)),
                    use_fast=bool(m_cfg.get("use_fast", False)),
                )
            )
            model = chat.model
            n_layers = int(qwen25vl_num_vision_layers(model))
            if not (0 <= int(layer_idx) < n_layers):
                raise ValueError(f"layer 越界：{layer_idx}（有效范围 0-{n_layers - 1}）")

            patch = Qwen25VLLayerPatch(
                layer_idx=int(layer_idx),
                method=str(method),
                target_submodule=str(target_submodule),
                lora_r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                vera_r=int(vera_r),
                seed=int(cfg.get("seed", 1234)),
                train_lm_head=bool(train_lm_head),
            )
            patch.apply(model)

            state = load_trainable_state(Path(ts_path).expanduser().resolve())
            apply_trainable_state(model, state, strict=bool(strict_load))

            chat_fn = lambda image, question, max_tokens: chat.chat(  # noqa: E731
                image, question, max_new_tokens=int(max_tokens)
            )

        else:
            raise ValueError(
                f"未知 model.type：{model_type!r}（支持：internvl2_hf / qwen25_vl_hf）"
            )
    else:
        chat_fn = build_chat_fn_from_model_cfg(dict(cfg["model"]))

    metrics_path = run_dir / "metrics.jsonl"
    progress_path = run_dir / "progress.json"

    # 进度刷新频率：
    # - 总样本很小（例如 limit_examples 分片后每 shard 只有几十条）时，
    #   若固定 200 会导致 progress.json 长时间不更新，主控显示“0/total”。
    # - 总样本很大时仍保持 200，避免频繁写盘。
    if total is None:
        progress_every = 200
    else:
        t = max(1, int(total))
        progress_every = max(1, min(200, t // 10))

    summary = run_eval_tasks(
        chat_fn=chat_fn,
        tasks=[task],
        metrics_path=metrics_path,
        save_predictions_csv=None,
        record_extra={"repeat": int(repeat), "seed": int(seed), "shard": int(shard_index)},
        resume_from_metrics_path=metrics_path if resume else None,
        resume_repeat=int(repeat) if resume else None,
        progress_path=progress_path,
        progress_total=int(total) if total is not None else None,
        progress_every=int(progress_every),
    )

    # 记录 from_trainable_state 的元信息（不影响 parallel 的聚合逻辑）
    if f_cfg:
        summary["meta"] = {
            "eval_from_trainable_state": {
                "trainable_state_path": str(f_cfg.get("trainable_state_path")),
                "method": str(f_cfg.get("method")),
                "layer": int(f_cfg.get("layer")),
                "target_submodule": str(f_cfg.get("target_submodule", "qkv")),
                "strict_load": bool(f_cfg.get("strict_load", True)),
            }
        }

    write_json(run_dir / "summary.json", summary)
    bsum = summary["benches"][str(bench).lower()]
    logger.info(
        "worker 完成：bench=%s shard=%d/%d n=%d acc=%.4f run_dir=%s",
        str(bench).lower(),
        int(shard_index),
        int(num_shards),
        int(bsum["n"]),
        float(bsum["acc"]),
        run_dir,
    )
