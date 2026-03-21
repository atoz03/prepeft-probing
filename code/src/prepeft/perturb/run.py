from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from prepeft.eval.internvl2_runtime import internvl2_chat
from prepeft.eval.runner import EvalTask, run_eval_tasks
from prepeft.eval.tasks import build_eval_tasks
from prepeft.model.internvl2_hf import load_internvl2_model_and_tokenizer
from prepeft.model.toy import ToyTransformerClassifier
from prepeft.peft.internvl2 import internvl2_num_vision_layers
from prepeft.perturb.act_noise import ActNoisePerturbation
from prepeft.perturb.add_noise import AddNoisePerturbation
from prepeft.perturb.base import TargetSpec
from prepeft.perturb.linear_noise import LinearNoisePerturbation
from prepeft.perturb.mul_noise import MulNoisePerturbation
from prepeft.perturb.path_noise import PathNoisePerturbation
from prepeft.utils.io import (
    append_jsonl,
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)
from prepeft.utils.seed import set_seed
from prepeft.utils.stats import median

logger = logging.getLogger(__name__)


def _load_existing_results_for_resume(run_dir: Path, *, types: list[str]) -> dict[str, Any]:
    """
    resume 时尽量保留已有 summary.json 的 results，避免中断后进度“看起来被清空”。
    仅保留本次配置 types 的交集（防止配置变更导致混杂）。
    """
    sp = run_dir / "summary.json"
    if not sp.exists():
        return {}
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    results = data.get("results")
    if not isinstance(results, dict):
        return {}
    out: dict[str, Any] = {}
    for t in types:
        v = results.get(str(t))
        out[str(t)] = dict(v) if isinstance(v, dict) else {}
    return out


def _try_load_base_from_cfg(
    cfg: dict[str, Any], *, run_dir: Path
) -> tuple[dict[str, Any] | None, float | None, dict[str, float] | None, str | None]:
    """
    从配置中指定的“外部 base 结果”复用基线，避免不同 run_dir 重复跑 base。

    支持字段：
    - eval.base_from_run_dir: 指向一个已完成/已写入 base 的 run_dir（可用相对路径）

    返回：(base_summary, base_overall, base_benches, base_source)
    """
    e = dict(cfg.get("eval") or {})
    base_from = e.get("base_from_run_dir")
    if base_from is None:
        return None, None, None, None

    base_dir = Path(str(base_from))
    if not base_dir.is_absolute():
        base_dir = (run_dir / base_dir).resolve()

    # 防止误配指向自身
    if base_dir.resolve() == run_dir.resolve():
        return None, None, None, None

    base_summary, base_overall, base_benches = _try_load_base_from_summary(base_dir)
    if base_summary is None or base_overall is None or base_benches is None:
        return None, None, None, None

    return base_summary, base_overall, base_benches, str(base_dir)


def _build_model(cfg: dict[str, Any]) -> nn.Module:
    m = cfg["model"]
    if m["type"] != "toy":
        raise ValueError("当前 perturb 仅支持 toy 模型")
    return ToyTransformerClassifier(
        n_layers=int(m["n_layers"]),
        d_model=int(m["d_model"]),
        n_heads=int(m["n_heads"]),
        d_ff=int(m["d_ff"]),
        n_classes=int(m["n_classes"]),
    )


def _make_data(
    cfg: dict[str, Any], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d = cfg["data"]
    m = cfg["model"]
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    x_train = torch.randn(int(d["n_train"]), int(d["seq_len"]), int(m["d_model"]), generator=g)
    x_eval = torch.randn(int(d["n_eval"]), int(d["seq_len"]), int(m["d_model"]), generator=g)
    # 固定一个 teacher 线性超平面生成标签，确保可复现且有意义
    teacher = torch.randn(int(m["d_model"]), int(m["n_classes"]), generator=g)
    y_train = (x_train.mean(dim=1) @ teacher).argmax(dim=-1)
    y_eval = (x_eval.mean(dim=1) @ teacher).argmax(dim=-1)
    return x_train, y_train, x_eval, y_eval


@torch.no_grad()
def _eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int) -> float:
    model.eval()
    correct = 0
    total = 0
    for i in range(0, x.size(0), batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model(xb)
        pred = logits.argmax(dim=-1)
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())
    return float(correct / max(total, 1))


def _build_perturb(name: str) -> Any:
    raise AssertionError("不应再调用：请使用 _build_perturb_from_cfg()")


def _type_params(*, perturb_cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """
    允许为每种扰动单独配置超参（对齐论文：不同扰动的 strength 语义不同）。

    支持：
    - perturb.type_params.<type>.strength
    - perturb.type_params.<type>.path_rank（仅 path_noise）
    - perturb.type_params.<type>.path_mode（仅 path_noise；bypass/approx）
    """
    tp = perturb_cfg.get("type_params", {}) or {}
    params = tp.get(str(name), {}) if isinstance(tp, dict) else {}
    return dict(params or {})


def _strength_for_type(*, perturb_cfg: dict[str, Any], name: str) -> float:
    params = _type_params(perturb_cfg=perturb_cfg, name=name)
    if "strength" in params and params["strength"] is not None:
        return float(params["strength"])
    return float(perturb_cfg.get("strength", 0.05))


def _path_rank_for_type(*, perturb_cfg: dict[str, Any], name: str) -> int:
    params = _type_params(perturb_cfg=perturb_cfg, name=name)
    if "path_rank" in params and params["path_rank"] is not None:
        return int(params["path_rank"])
    return int(perturb_cfg.get("path_rank", 32))


def _build_perturb_from_cfg(name: str, *, perturb_cfg: dict[str, Any]) -> Any:
    if name == "add_noise":
        return AddNoisePerturbation()
    if name == "mul_noise":
        return MulNoisePerturbation()
    if name == "linear_noise":
        return LinearNoisePerturbation()
    if name == "act_noise":
        return ActNoisePerturbation()
    if name == "path_noise":
        # 对齐论文：PathNoise 的 x-y 中 x 是 SVD 截断 rank，y 是 strength
        params = _type_params(perturb_cfg=perturb_cfg, name=name)
        rank = _path_rank_for_type(perturb_cfg=perturb_cfg, name=name)
        mode = str(params.get("path_mode", "bypass")).strip().lower()
        return PathNoisePerturbation(rank=rank, mode=mode)
    raise ValueError(f"未知扰动类型：{name}")


def _layers_from_segments(segments: list[list[int]]) -> list[int]:
    out: list[int] = []
    for s, e in segments:
        out.extend(list(range(int(s), int(e) + 1)))
    return out


def _layer_indices_from_cfg(*, p_cfg: dict[str, Any], n_layers: int) -> list[int]:
    """
    解析 layerwise 的层选择子集（用于多卡分片跑全量交付）。
    - 默认：0..n_layers-1
    - layer_indices: [0, 3, 7] 显式指定
    - layer_range: [s, e] 指定闭区间
    """
    if "layer_indices" in p_cfg and p_cfg["layer_indices"] is not None:
        idxs = [int(x) for x in list(p_cfg["layer_indices"])]
        return [i for i in idxs if 0 <= i < int(n_layers)]
    if "layer_range" in p_cfg and p_cfg["layer_range"] is not None:
        s, e = list(p_cfg["layer_range"])
        s_i = int(s)
        e_i = int(e)
        if e_i < s_i:
            s_i, e_i = e_i, s_i
        s_i = max(s_i, 0)
        e_i = min(e_i, int(n_layers) - 1)
        return list(range(s_i, e_i + 1))
    return list(range(int(n_layers)))


def _load_existing_metrics(metrics_path: Path) -> dict[tuple[str, str, int | None], dict[str, Any]]:
    if not metrics_path.exists():
        return {}
    out: dict[tuple[str, str, int | None], dict[str, Any]] = {}
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        p = rec.get("type")
        t = rec.get("target")
        if p is None or t is None:
            continue
        r = rec.get("repeat")
        key = (str(p), str(t), int(r) if r is not None else None)
        out[key] = rec
    return out


def _try_load_base_from_summary(
    run_dir: Path,
) -> tuple[dict[str, Any] | None, float | None, dict[str, float] | None]:
    p = run_dir / "summary.json"
    if not p.exists():
        return None, None, None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None, None, None

    # 1) perturb.run 的 summary：包含 base/base_overall/base_benches
    base = data.get("base")
    base_overall = data.get("base_overall")
    base_benches = data.get("base_benches")
    if isinstance(base, dict) and base_overall is not None:
        if not isinstance(base_benches, dict):
            return base, float(base_overall), None
        return base, float(base_overall), {str(k): float(v) for k, v in base_benches.items()}

    # 2) eval.* 的 summary：仅包含 overall/benches（用于直接复用 E0 base）
    overall = data.get("overall") if isinstance(data, dict) else None
    benches = data.get("benches") if isinstance(data, dict) else None
    if not isinstance(overall, dict) or "acc" not in overall:
        return None, None, None
    if not isinstance(benches, dict):
        return None, None, None
    try:
        base_overall_f = float(overall.get("acc"))
    except Exception:  # noqa: BLE001
        return None, None, None
    base_benches_out: dict[str, float] = {}
    for k, v in benches.items():
        if not isinstance(v, dict) or "acc" not in v:
            continue
        try:
            base_benches_out[str(k)] = float(v.get("acc"))
        except Exception:  # noqa: BLE001
            continue
    if not base_benches_out:
        return None, None, None
    return data, base_overall_f, base_benches_out


def run_perturb_experiment(config_path: str, run_dir: Path, *, resume: bool = False) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    seed = int(cfg.get("seed", 1234))
    set_seed(seed)

    model_type = str(cfg.get("model", {}).get("type", "")).strip().lower()

    if model_type == "internvl2_hf":
        _run_perturb_internvl2(cfg, run_dir=run_dir, resume=resume)
        return
    if model_type in {"qwen25_vl_hf", "qwen2_5_vl_hf"}:
        _run_perturb_qwen25vl(cfg, run_dir=run_dir, resume=resume)
        return

    device = str(cfg.get("device", "cpu"))
    model = _build_model(cfg).to(device)
    x_train, y_train, x_eval, y_eval = _make_data(cfg, seed=seed)
    x_eval = x_eval.to(device)
    y_eval = y_eval.to(device)

    d = cfg["data"]
    base_acc = _eval_acc(model, x_eval, y_eval, batch_size=int(d["batch_size"]))

    p_cfg = cfg["perturb"]
    repeats = int(p_cfg.get("repeats", 3))
    default_strength = float(p_cfg.get("strength", 0.05))
    mode = str(p_cfg.get("mode", "segmented"))
    target_submodule = str(p_cfg.get("target_submodule", "qkv"))
    types = list(p_cfg.get("types", ["add_noise"]))

    metrics_path = run_dir / "metrics.jsonl"
    existing = _load_existing_metrics(metrics_path) if resume else {}
    summary: dict[str, Any] = {
        "base_acc": base_acc,
        "mode": mode,
        "strength": default_strength,
        "type_strengths": {
            str(t): _strength_for_type(perturb_cfg=p_cfg, name=str(t)) for t in types
        },
        "types": types,
        "results": _load_existing_results_for_resume(run_dir, types=[str(t) for t in types])
        if resume
        else {},
    }
    # 先落盘一次，避免中途崩溃导致 base 白跑
    write_json(run_dir / "summary.json", summary)

    if mode == "segmented":
        segments = list(p_cfg.get("segments", []))
        targets = [
            (f"{s}-{e}", _layers_from_segments([seg]))
            for seg, (s, e) in zip(segments, segments, strict=True)
        ]
        # 上面一行的 zip 写法较怪，改为显式构造（避免 YAML 解析差异）
        targets = []
        for s, e in segments:
            targets.append((f"{int(s)}-{int(e)}", list(range(int(s), int(e) + 1))))
    elif mode == "layerwise":
        n_layers = int(cfg["model"]["n_layers"])
        layer_indices = _layer_indices_from_cfg(p_cfg=p_cfg, n_layers=n_layers)
        targets = [(str(i), [i]) for i in layer_indices]
    else:
        raise ValueError(f"未知 mode：{mode}")

    for perturb_name in types:
        per_target: dict[str, Any] = {}
        for tag, layer_indices in tqdm(targets, desc=f"perturb={perturb_name}"):
            if resume and (str(perturb_name), str(tag), None) in existing:
                # toy：每个 (type,target) 只落盘一条记录
                rec = existing[(str(perturb_name), str(tag), None)]
                per_target[str(tag)] = {
                    "median": float(rec["median"]),
                    "delta": float(rec["delta"]),
                    "scores": list(rec["scores"]),
                }
                continue
            scores: list[float] = []
            for r in range(repeats):
                # 每次重复从同一初始权重出发，保证可比性
                model_r = _build_model(cfg).to(device)
                pert = _build_perturb_from_cfg(str(perturb_name), perturb_cfg=p_cfg)
                pert.apply(
                    model_r,
                    target=TargetSpec(layer_indices=layer_indices, submodule=target_submodule),
                    strength=_strength_for_type(perturb_cfg=p_cfg, name=str(perturb_name)),
                    seed=seed + 1000 * r,
                )
                acc = _eval_acc(model_r, x_eval, y_eval, batch_size=int(d["batch_size"]))
                scores.append(acc)
                pert.remove(model_r)
            med = median(scores)
            delta = med - base_acc
            rec = {
                "type": perturb_name,
                "target": tag,
                "scores": scores,
                "median": med,
                "delta": delta,
                "base": base_acc,
            }
            append_jsonl(metrics_path, rec)
            per_target[tag] = {"median": med, "delta": delta, "scores": scores}
        summary["results"][perturb_name] = per_target
        write_json(run_dir / "summary.json", summary)

    # 产物表格：便于后续导入画图/对齐论文表格口径
    flat_rows = []
    for p_name, targets_dict in summary["results"].items():
        for tag, v in targets_dict.items():
            flat_rows.append(
                {"type": p_name, "target": tag, "median": v["median"], "delta": v["delta"]}
            )
    import pandas as pd

    pd.DataFrame(flat_rows).to_csv(artifacts.tables_dir / "perturb_summary.csv", index=False)
    logger.info("扰动实验完成：%s", run_dir)


def _parse_eval_tasks(e: dict[str, Any]) -> list[EvalTask]:
    # 兼容本地数据集（local_dir）与 limit_examples 等字段
    return build_eval_tasks(dict(e))


def _run_perturb_qwen25vl(cfg: dict[str, Any], run_dir: Path, *, resume: bool) -> None:
    """
    Qwen2.5-VL 的 pre-PEFT 扰动实验：
    - 在视觉 ViT 的 fused qkv 线性层上注入扰动
    - 每次注入后跑 eval.benches 评测，记录 overall acc 的变化
    """
    m = cfg["model"]
    device = str(m.get("device", "cuda"))
    dtype = str(m.get("dtype", "bfloat16"))
    answer_only = bool(m.get("answer_only", True))
    use_fast = bool(m.get("use_fast", False))

    tasks = _parse_eval_tasks(cfg["eval"])

    p_cfg = cfg["perturb"]
    repeats = int(p_cfg.get("repeats", 3))
    default_strength = float(p_cfg.get("strength", 0.05))
    mode = str(p_cfg.get("mode", "segmented"))
    target_submodule = str(p_cfg.get("target_submodule", "qkv"))
    types = list(p_cfg.get("types", ["add_noise"]))
    existing = _load_existing_metrics(run_dir / "metrics.jsonl") if resume else {}

    fts_cfg = dict(
        p_cfg.get("from_trainable_state") or p_cfg.get("peft_from_trainable_state") or {}
    )
    use_trainable_state = bool(fts_cfg.get("enabled", False))

    if use_trainable_state and mode != "layerwise":
        raise ValueError("perturb.from_trainable_state 仅支持 mode=layerwise（逐层）")

    base_summary = None
    base_overall = None
    base_benches = None
    base_source = None

    # 优先尝试从配置指定的其他 run_dir 复用 base（避免重复评测）
    base_summary, base_overall, base_benches, base_source = _try_load_base_from_cfg(
        cfg, run_dir=run_dir
    )

    if resume:
        s, o, b = _try_load_base_from_summary(run_dir)
        if s is not None and o is not None and b is not None:
            base_summary, base_overall, base_benches = s, o, b
            base_source = str(run_dir)
    if base_summary is None or base_overall is None:
        from prepeft.eval.qwen25_vl import Qwen25VLChat, Qwen25VLConfig  # noqa: PLC0415

        chat0 = Qwen25VLChat(
            Qwen25VLConfig(
                snapshot_dir=str(m["snapshot_dir"]),
                device=device,
                dtype=dtype,
                answer_only=answer_only,
                use_fast=use_fast,
            )
        )

        def chat_fn(image, question, max_tokens: int):
            return chat0.chat(image, question, max_new_tokens=int(max_tokens))

        base_summary = run_eval_tasks(
            chat_fn=chat_fn, tasks=tasks, metrics_path=None, save_predictions_csv=None
        )
        base_overall = float(base_summary["overall"]["acc"])
        base_benches = {
            str(k): float(v["acc"]) for k, v in dict(base_summary.get("benches", {})).items()
        }
        base_source = "computed"

        # 释放 base 模型，避免 trainable_state 路径下重复占用显存
        try:
            import torch  # noqa: PLC0415

            del chat0
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    assert base_benches is not None

    if mode == "segmented":
        segments = list(p_cfg.get("segments", []))
        targets = []
        for s, e in segments:
            targets.append((f"{int(s)}-{int(e)}", list(range(int(s), int(e) + 1))))
    elif mode == "layerwise":
        from prepeft.eval.qwen25_vl import Qwen25VLChat, Qwen25VLConfig  # noqa: PLC0415
        from prepeft.peft.qwen25vl import qwen25vl_num_vision_layers  # noqa: PLC0415

        if use_trainable_state:
            chat0 = Qwen25VLChat(
                Qwen25VLConfig(
                    snapshot_dir=str(m["snapshot_dir"]),
                    device=device,
                    dtype=dtype,
                    answer_only=answer_only,
                    use_fast=use_fast,
                )
            )
            n_layers = int(qwen25vl_num_vision_layers(chat0.model))
            try:
                import torch  # noqa: PLC0415

                del chat0
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        else:
            chat = Qwen25VLChat(
                Qwen25VLConfig(
                    snapshot_dir=str(m["snapshot_dir"]),
                    device=device,
                    dtype=dtype,
                    answer_only=answer_only,
                    use_fast=use_fast,
                )
            )
            n_layers = int(qwen25vl_num_vision_layers(chat.model))
        layer_indices = _layer_indices_from_cfg(p_cfg=p_cfg, n_layers=n_layers)
        targets = [(str(i), [i]) for i in layer_indices]
    else:
        raise ValueError(f"未知 mode：{mode}")

    metrics_path = run_dir / "metrics.jsonl"
    summary: dict[str, Any] = {
        "base": base_summary,
        "base_overall": base_overall,
        "base_benches": base_benches,
        "base_source": base_source,
        "mode": mode,
        "strength": default_strength,
        "type_strengths": {
            str(t): _strength_for_type(perturb_cfg=p_cfg, name=str(t)) for t in types
        },
        "types": types,
        "results": _load_existing_results_for_resume(run_dir, types=[str(t) for t in types])
        if resume
        else {},
    }
    if use_trainable_state:
        summary["trained_from_trainable_state"] = {
            "enabled": True,
            "peft_root": str(fts_cfg.get("peft_root", "")),
            "backbone": str(fts_cfg.get("backbone", "")),
            "method": str(fts_cfg.get("method", "")),
            "seed": str(fts_cfg.get("seed", "")),
            "lr": str(fts_cfg.get("lr", "")),
            "repeat": int(fts_cfg.get("repeat", 0)),
            "strict_load": bool(fts_cfg.get("strict_load", True)),
        }
    # 先落盘一次，避免 base 评测白跑
    write_json(run_dir / "summary.json", summary)

    if use_trainable_state:
        from prepeft.eval.qwen25_vl import Qwen25VLChat, Qwen25VLConfig  # noqa: PLC0415
        from prepeft.peft.qwen25vl import Qwen25VLLayerPatch  # noqa: PLC0415
        from prepeft.utils.trainable_state import (  # noqa: PLC0415
            apply_trainable_state,
            load_trainable_state,
            resolve_layerwise_trainable_state_path,
        )

        peft_root = fts_cfg.get("peft_root", None)
        if peft_root is None:
            raise ValueError("perturb.from_trainable_state.peft_root 不能为空")
        backbone = str(fts_cfg.get("backbone", "")).strip()
        if not backbone:
            raise ValueError("perturb.from_trainable_state.backbone 不能为空")
        method = str(fts_cfg.get("method", "")).strip().lower()
        if not method:
            raise ValueError("perturb.from_trainable_state.method 不能为空")
        seed_str = str(fts_cfg.get("seed", "")).strip()
        if not seed_str:
            raise ValueError("perturb.from_trainable_state.seed 不能为空（例如 '2234'）")
        lr_str = str(fts_cfg.get("lr", "")).strip()
        if not lr_str:
            raise ValueError("perturb.from_trainable_state.lr 不能为空（例如 '4e-5'）")
        ts_repeat = int(fts_cfg.get("repeat", 0))
        strict_load = bool(fts_cfg.get("strict_load", True))

        patch_target_submodule = (
            str(fts_cfg.get("target_submodule", target_submodule)).strip().lower()
        )
        lora_r = int(fts_cfg.get("lora_r", 32))
        lora_alpha = int(fts_cfg.get("lora_alpha", 256))
        lora_dropout = float(fts_cfg.get("lora_dropout", 0.05))
        # 默认对齐 Stage0 逐层 PEFT 的口径（当前 Stage0 使用 vera_r=32）
        vera_r = int(fts_cfg.get("vera_r", 32))
        train_lm_head = bool(fts_cfg.get("train_lm_head", False))

        for t in types:
            summary["results"].setdefault(str(t), {})

        for tag, layer_indices in tqdm(targets, desc="target=layer"):
            if len(layer_indices) != 1:
                raise ValueError(
                    "from_trainable_state 仅支持单层目标，但得到："
                    f"target={tag} layers={layer_indices}"
                )
            layer_idx = int(layer_indices[0])

            chat = Qwen25VLChat(
                Qwen25VLConfig(
                    snapshot_dir=str(m["snapshot_dir"]),
                    device=device,
                    dtype=dtype,
                    answer_only=answer_only,
                    use_fast=use_fast,
                )
            )
            model = chat.model

            def chat_fn(image, question, max_tokens: int, _chat=chat):
                return _chat.chat(image, question, max_new_tokens=int(max_tokens))

            patch = Qwen25VLLayerPatch(
                layer_idx=int(layer_idx),
                method=method,
                target_submodule=patch_target_submodule,
                lora_r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                vera_r=int(vera_r),
                seed=int(cfg.get("seed", 1234)),
                train_lm_head=bool(train_lm_head),
            )
            patch.apply(model)
            ts_path = resolve_layerwise_trainable_state_path(
                peft_root=peft_root,
                backbone=backbone,
                method=method,
                seed=seed_str,
                lr=lr_str,
                layer=int(layer_idx),
                repeat=int(ts_repeat),
            )
            state = load_trainable_state(ts_path)
            apply_trainable_state(model, state, strict=strict_load)

            for perturb_name in types:
                runs: list[dict[str, Any]] = []
                for r in range(repeats):
                    k = (str(perturb_name), str(tag), int(r))
                    if resume and k in existing:
                        runs.append(existing[k])
                        continue

                    pert = _build_perturb_from_cfg(str(perturb_name), perturb_cfg=p_cfg)
                    pert.apply(
                        model,
                        target=TargetSpec(
                            layer_indices=[int(layer_idx)], submodule=target_submodule
                        ),
                        strength=_strength_for_type(perturb_cfg=p_cfg, name=str(perturb_name)),
                        seed=int(cfg.get("seed", 1234)) + 1000 * r,
                    )
                    model.eval()
                    try:
                        eval_summary = run_eval_tasks(
                            chat_fn=chat_fn,
                            tasks=tasks,
                            metrics_path=None,
                            save_predictions_csv=None,
                        )
                    finally:
                        pert.remove(model)

                    overall = float(eval_summary["overall"]["acc"])
                    benches = {
                        str(k): float(v["acc"])
                        for k, v in dict(eval_summary.get("benches", {})).items()
                    }
                    rec = {
                        "type": str(perturb_name),
                        "target": str(tag),
                        "repeat": int(r),
                        "overall": overall,
                        "delta_overall": overall - base_overall,
                        "benches": benches,
                        "delta_benches": {
                            k: v - base_benches.get(k, 0.0) for k, v in benches.items()
                        },
                        "eval": eval_summary,
                        "method": method,
                        "trainable_state_path": str(ts_path),
                    }
                    runs.append(rec)
                    append_jsonl(metrics_path, rec)

                med_overall = median([x["overall"] for x in runs]) if runs else float("nan")
                med_benches: dict[str, float] = {}
                if runs:
                    for b in base_benches.keys():
                        vals = [float(x.get("benches", {}).get(b, 0.0)) for x in runs]
                        if vals:
                            med_benches[b] = median(vals)
                summary["results"][str(perturb_name)][str(tag)] = {
                    "median_overall": med_overall,
                    "delta_overall": med_overall - base_overall,
                    "median_benches": med_benches,
                    "delta_benches": {
                        k: v - base_benches.get(k, 0.0) for k, v in med_benches.items()
                    },
                    "runs": runs,
                }
                write_json(run_dir / "summary.json", summary)

            try:
                import torch  # noqa: PLC0415

                del chat
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
    else:
        from prepeft.eval.qwen25_vl import Qwen25VLChat, Qwen25VLConfig  # noqa: PLC0415

        if mode == "segmented":
            chat = Qwen25VLChat(
                Qwen25VLConfig(
                    snapshot_dir=str(m["snapshot_dir"]),
                    device=device,
                    dtype=dtype,
                    answer_only=answer_only,
                    use_fast=use_fast,
                )
            )

        def chat_fn(image, question, max_tokens: int):
            return chat.chat(image, question, max_new_tokens=int(max_tokens))

        model = chat.model

        for perturb_name in types:
            per_target: dict[str, Any] = {}
            for tag, layer_indices in tqdm(targets, desc=f"perturb={perturb_name}"):
                runs: list[dict[str, Any]] = []
                for r in range(repeats):
                    k = (str(perturb_name), str(tag), int(r))
                    if resume and k in existing:
                        runs.append(existing[k])
                        continue

                    pert = _build_perturb_from_cfg(str(perturb_name), perturb_cfg=p_cfg)
                    pert.apply(
                        model,
                        target=TargetSpec(
                            layer_indices=list(layer_indices), submodule=target_submodule
                        ),
                        strength=_strength_for_type(perturb_cfg=p_cfg, name=str(perturb_name)),
                        seed=int(cfg.get("seed", 1234)) + 1000 * r,
                    )
                    model.eval()
                    eval_summary = run_eval_tasks(
                        chat_fn=chat_fn, tasks=tasks, metrics_path=None, save_predictions_csv=None
                    )
                    pert.remove(model)

                    overall = float(eval_summary["overall"]["acc"])
                    benches = {
                        str(k): float(v["acc"])
                        for k, v in dict(eval_summary.get("benches", {})).items()
                    }
                    rec = {
                        "type": str(perturb_name),
                        "target": str(tag),
                        "repeat": int(r),
                        "overall": overall,
                        "delta_overall": overall - base_overall,
                        "benches": benches,
                        "delta_benches": {
                            k: v - base_benches.get(k, 0.0) for k, v in benches.items()
                        },
                        "eval": eval_summary,
                    }
                    runs.append(rec)
                    append_jsonl(metrics_path, rec)

                med_overall = median([x["overall"] for x in runs])
                med_benches: dict[str, float] = {}
                if runs:
                    for b in base_benches.keys():
                        vals = [float(x.get("benches", {}).get(b, 0.0)) for x in runs]
                        if vals:
                            med_benches[b] = median(vals)
                per_target[tag] = {
                    "median_overall": med_overall,
                    "delta_overall": med_overall - base_overall,
                    "median_benches": med_benches,
                    "delta_benches": {
                        k: v - base_benches.get(k, 0.0) for k, v in med_benches.items()
                    },
                    "runs": runs,
                }
            summary["results"][str(perturb_name)] = per_target
            write_json(run_dir / "summary.json", summary)

    import pandas as pd

    rows = []
    for p_name, targets_dict in summary["results"].items():
        for t, v in targets_dict.items():
            rows.append(
                {
                    "type": p_name,
                    "target": t,
                    "metric": "overall",
                    "median": v["median_overall"],
                    "delta": v["delta_overall"],
                }
            )
            for b, m in dict(v.get("median_benches", {})).items():
                rows.append(
                    {
                        "type": p_name,
                        "target": t,
                        "metric": b,
                        "median": m,
                        "delta": float(v.get("delta_benches", {}).get(b, 0.0)),
                    }
                )
    pd.DataFrame(rows).to_csv(
        ensure_artifacts(run_dir).tables_dir / "perturb_summary.csv", index=False
    )
    logger.info("扰动实验（Qwen2.5-VL）完成：%s", run_dir)


def _run_perturb_internvl2(cfg: dict[str, Any], run_dir: Path, *, resume: bool) -> None:
    """
    InternVL2 的 pre-PEFT 扰动实验：
    - 在 vision encoder 的 qkv 线性层（fused）上注入扰动
    - 每次注入后跑 eval.benches 评测，记录各基准 acc 与 overall acc
    """
    m = cfg["model"]
    device = str(m.get("device", "cuda"))
    dtype = str(m.get("dtype", "bfloat16"))
    image_size = int(m.get("image_size", 448))
    max_num_tiles = int(m.get("max_num_tiles", 12))

    tasks = _parse_eval_tasks(cfg["eval"])

    p_cfg = cfg["perturb"]
    repeats = int(p_cfg.get("repeats", 3))
    default_strength = float(p_cfg.get("strength", 0.05))
    mode = str(p_cfg.get("mode", "segmented"))
    target_submodule = str(p_cfg.get("target_submodule", "qkv"))
    types = list(p_cfg.get("types", ["add_noise"]))
    existing = _load_existing_metrics(run_dir / "metrics.jsonl") if resume else {}

    # 可选：在“训后模型（trainable_state）”上做扰动评测。
    # 说明：这里的 trainable_state 对应 Stage0/逐层 PEFT 的落盘产物（每层一个 pt）。
    fts_cfg = dict(
        p_cfg.get("from_trainable_state") or p_cfg.get("peft_from_trainable_state") or {}
    )
    use_trainable_state = bool(fts_cfg.get("enabled", False))

    if use_trainable_state and mode != "layerwise":
        raise ValueError("perturb.from_trainable_state 仅支持 mode=layerwise（逐层）")

    base_summary = None
    base_overall = None
    base_benches = None
    base_source = None

    # 优先尝试从配置指定的其他 run_dir 复用 base（避免重复评测）
    base_summary, base_overall, base_benches, base_source = _try_load_base_from_cfg(
        cfg, run_dir=run_dir
    )

    if resume:
        s, o, b = _try_load_base_from_summary(run_dir)
        if s is not None and o is not None and b is not None:
            base_summary, base_overall, base_benches = s, o, b
            base_source = str(run_dir)
    if base_summary is None or base_overall is None:
        # 计算 base 时不引入任何 trainable_state（仍然是未训练的原始 backbone）。
        model, tokenizer = load_internvl2_model_and_tokenizer(
            snapshot_dir=str(m["snapshot_dir"]), device=device, dtype=dtype
        )

        def chat_fn(image, question, max_tokens: int):
            return internvl2_chat(
                model=model,
                tokenizer=tokenizer,
                image=image,
                question=question,
                max_new_tokens=int(max_tokens),
                image_size=image_size,
                max_num_tiles=max_num_tiles,
                dtype=dtype,
                device=device,
            )

        base_summary = run_eval_tasks(
            chat_fn=chat_fn, tasks=tasks, metrics_path=None, save_predictions_csv=None
        )
        base_overall = float(base_summary["overall"]["acc"])
        base_benches = {
            str(k): float(v["acc"]) for k, v in dict(base_summary.get("benches", {})).items()
        }
        base_source = "computed"
        # 释放 base 模型，避免后续 trainable_state 路径下重复占用显存
        try:
            import torch  # noqa: PLC0415

            del model, tokenizer
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    assert base_benches is not None

    if mode == "segmented":
        segments = list(p_cfg.get("segments", []))
        targets = []
        for s, e in segments:
            targets.append((f"{int(s)}-{int(e)}", list(range(int(s), int(e) + 1))))
    elif mode == "layerwise":
        if use_trainable_state:
            # 仅用于拿到 n_layers（随后会在每个 layer 上独立加载模型+trainable_state）
            from prepeft.eval.internvl2 import InternVL2Chat, InternVL2Config  # noqa: PLC0415

            chat0 = InternVL2Chat(
                InternVL2Config(
                    snapshot_dir=str(m["snapshot_dir"]),
                    device=device,
                    dtype=dtype,
                    max_num_tiles=max_num_tiles,
                    image_size=image_size,
                )
            )
            n_layers = int(internvl2_num_vision_layers(chat0.model))
            try:
                import torch  # noqa: PLC0415

                del chat0
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        else:
            model, tokenizer = load_internvl2_model_and_tokenizer(
                snapshot_dir=str(m["snapshot_dir"]), device=device, dtype=dtype
            )
            n_layers = internvl2_num_vision_layers(model)
        layer_indices = _layer_indices_from_cfg(p_cfg=p_cfg, n_layers=n_layers)
        targets = [(str(i), [i]) for i in layer_indices]
    else:
        raise ValueError(f"未知 mode：{mode}")

    metrics_path = run_dir / "metrics.jsonl"
    summary: dict[str, Any] = {
        "base": base_summary,
        "base_overall": base_overall,
        "base_benches": base_benches,
        "base_source": base_source,
        "mode": mode,
        "strength": default_strength,
        "type_strengths": {
            str(t): _strength_for_type(perturb_cfg=p_cfg, name=str(t)) for t in types
        },
        "types": types,
        "results": _load_existing_results_for_resume(run_dir, types=[str(t) for t in types])
        if resume
        else {},
    }
    if use_trainable_state:
        summary["trained_from_trainable_state"] = {
            "enabled": True,
            "peft_root": str(fts_cfg.get("peft_root", "")),
            "backbone": str(fts_cfg.get("backbone", "")),
            "method": str(fts_cfg.get("method", "")),
            "seed": str(fts_cfg.get("seed", "")),
            "lr": str(fts_cfg.get("lr", "")),
            "repeat": int(fts_cfg.get("repeat", 0)),
            "strict_load": bool(fts_cfg.get("strict_load", True)),
        }
    # 先落盘一次，避免 base 评测白跑
    write_json(run_dir / "summary.json", summary)

    if use_trainable_state:
        # 逐层从 trainable_state 构建“训后模型”，再注入扰动并评测。
        from prepeft.eval.internvl2 import InternVL2Chat, InternVL2Config  # noqa: PLC0415
        from prepeft.peft.internvl2 import InternVL2LayerPatch  # noqa: PLC0415
        from prepeft.utils.trainable_state import (  # noqa: PLC0415
            apply_trainable_state,
            load_trainable_state,
            resolve_layerwise_trainable_state_path,
        )

        peft_root = fts_cfg.get("peft_root", None)
        if peft_root is None:
            raise ValueError("perturb.from_trainable_state.peft_root 不能为空")
        backbone = str(fts_cfg.get("backbone", "")).strip()
        if not backbone:
            raise ValueError("perturb.from_trainable_state.backbone 不能为空")
        method = str(fts_cfg.get("method", "")).strip().lower()
        if not method:
            raise ValueError("perturb.from_trainable_state.method 不能为空")
        seed_str = str(fts_cfg.get("seed", "")).strip()
        if not seed_str:
            raise ValueError("perturb.from_trainable_state.seed 不能为空（例如 '2234'）")
        lr_str = str(fts_cfg.get("lr", "")).strip()
        if not lr_str:
            raise ValueError("perturb.from_trainable_state.lr 不能为空（例如 '4e-5'）")
        ts_repeat = int(fts_cfg.get("repeat", 0))
        strict_load = bool(fts_cfg.get("strict_load", True))

        patch_target_submodule = (
            str(fts_cfg.get("target_submodule", target_submodule)).strip().lower()
        )
        lora_r = int(fts_cfg.get("lora_r", 32))
        lora_alpha = int(fts_cfg.get("lora_alpha", 256))
        lora_dropout = float(fts_cfg.get("lora_dropout", 0.05))
        # 默认对齐 Stage0 逐层 PEFT 的口径（当前 Stage0 使用 vera_r=32）
        vera_r = int(fts_cfg.get("vera_r", 32))
        train_lm_head = bool(fts_cfg.get("train_lm_head", False))

        # 预填 results 外层结构，便于断点续跑时增量写入
        for t in types:
            summary["results"].setdefault(str(t), {})

        for tag, layer_indices in tqdm(targets, desc="target=layer"):
            if len(layer_indices) != 1:
                raise ValueError(
                    "from_trainable_state 仅支持单层目标，但得到："
                    f"target={tag} layers={layer_indices}"
                )
            layer_idx = int(layer_indices[0])

            chat = InternVL2Chat(
                InternVL2Config(
                    snapshot_dir=str(m["snapshot_dir"]),
                    device=device,
                    dtype=dtype,
                    max_num_tiles=max_num_tiles,
                    image_size=image_size,
                )
            )
            model = chat.model

            def chat_fn(image, question, max_tokens: int, _chat=chat):
                return _chat.chat(image, question, max_new_tokens=int(max_tokens))

            patch = InternVL2LayerPatch(
                layer_idx=int(layer_idx),
                method=method,
                target_submodule=patch_target_submodule,
                lora_r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                vera_r=int(vera_r),
                seed=int(cfg.get("seed", 1234)),
                train_lm_head=bool(train_lm_head),
            )
            patch.apply(model)
            ts_path = resolve_layerwise_trainable_state_path(
                peft_root=peft_root,
                backbone=backbone,
                method=method,
                seed=seed_str,
                lr=lr_str,
                layer=int(layer_idx),
                repeat=int(ts_repeat),
            )
            state = load_trainable_state(ts_path)
            apply_trainable_state(model, state, strict=strict_load)

            for perturb_name in types:
                runs: list[dict[str, Any]] = []
                for r in range(repeats):
                    k = (str(perturb_name), str(tag), int(r))
                    if resume and k in existing:
                        runs.append(existing[k])
                        continue

                    pert = _build_perturb_from_cfg(str(perturb_name), perturb_cfg=p_cfg)
                    pert.apply(
                        model,
                        target=TargetSpec(
                            layer_indices=[int(layer_idx)], submodule=target_submodule
                        ),
                        strength=_strength_for_type(perturb_cfg=p_cfg, name=str(perturb_name)),
                        seed=int(cfg.get("seed", 1234)) + 1000 * r,
                    )
                    model.eval()
                    try:
                        eval_summary = run_eval_tasks(
                            chat_fn=chat_fn,
                            tasks=tasks,
                            metrics_path=None,
                            save_predictions_csv=None,
                        )
                    finally:
                        model.train()
                        pert.remove(model)

                    overall = float(eval_summary["overall"]["acc"])
                    benches = {
                        str(k): float(v["acc"])
                        for k, v in dict(eval_summary.get("benches", {})).items()
                    }
                    rec = {
                        "type": str(perturb_name),
                        "target": str(tag),
                        "repeat": int(r),
                        "overall": overall,
                        "delta_overall": overall - base_overall,
                        "benches": benches,
                        "delta_benches": {
                            k: v - base_benches.get(k, 0.0) for k, v in benches.items()
                        },
                        "eval": eval_summary,
                        "method": method,
                        "trainable_state_path": str(ts_path),
                    }
                    runs.append(rec)
                    append_jsonl(metrics_path, rec)

                med_overall = median([x["overall"] for x in runs]) if runs else float("nan")
                med_benches: dict[str, float] = {}
                if runs:
                    for b in base_benches.keys():
                        vals = [float(x.get("benches", {}).get(b, 0.0)) for x in runs]
                        if vals:
                            med_benches[b] = median(vals)
                summary["results"][str(perturb_name)][str(tag)] = {
                    "median_overall": med_overall,
                    "delta_overall": med_overall - base_overall,
                    "median_benches": med_benches,
                    "delta_benches": {
                        k: v - base_benches.get(k, 0.0) for k, v in med_benches.items()
                    },
                    "runs": runs,
                }
                write_json(run_dir / "summary.json", summary)

            # 释放该层模型，避免显存累积
            try:
                import torch  # noqa: PLC0415

                del chat
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
    else:
        if mode == "segmented":
            model, tokenizer = load_internvl2_model_and_tokenizer(
                snapshot_dir=str(m["snapshot_dir"]), device=device, dtype=dtype
            )

        def chat_fn(image, question, max_tokens: int):
            return internvl2_chat(
                model=model,
                tokenizer=tokenizer,
                image=image,
                question=question,
                max_new_tokens=int(max_tokens),
                image_size=image_size,
                max_num_tiles=max_num_tiles,
                dtype=dtype,
                device=device,
            )

        for perturb_name in types:
            per_target: dict[str, Any] = {}
            for tag, layer_indices in tqdm(targets, desc=f"perturb={perturb_name}"):
                runs: list[dict[str, Any]] = []
                for r in range(repeats):
                    k = (str(perturb_name), str(tag), int(r))
                    if resume and k in existing:
                        runs.append(existing[k])
                        continue

                    pert = _build_perturb_from_cfg(str(perturb_name), perturb_cfg=p_cfg)
                    pert.apply(
                        model,
                        target=TargetSpec(
                            layer_indices=list(layer_indices), submodule=target_submodule
                        ),
                        strength=_strength_for_type(perturb_cfg=p_cfg, name=str(perturb_name)),
                        seed=int(cfg.get("seed", 1234)) + 1000 * r,
                    )
                    model.eval()
                    eval_summary = run_eval_tasks(
                        chat_fn=chat_fn, tasks=tasks, metrics_path=None, save_predictions_csv=None
                    )
                    model.train()
                    pert.remove(model)

                    overall = float(eval_summary["overall"]["acc"])
                    benches = {
                        str(k): float(v["acc"])
                        for k, v in dict(eval_summary.get("benches", {})).items()
                    }
                    rec = {
                        "type": str(perturb_name),
                        "target": str(tag),
                        "repeat": int(r),
                        "overall": overall,
                        "delta_overall": overall - base_overall,
                        "benches": benches,
                        "delta_benches": {
                            k: v - base_benches.get(k, 0.0) for k, v in benches.items()
                        },
                        "eval": eval_summary,
                    }
                    runs.append(rec)
                    append_jsonl(metrics_path, rec)

                # 聚合：按 bench/overall 取 median
                med_overall = median([x["overall"] for x in runs])
                med_benches: dict[str, float] = {}
                if runs:
                    for b in base_benches.keys():
                        vals = [float(x.get("benches", {}).get(b, 0.0)) for x in runs]
                        if vals:
                            med_benches[b] = median(vals)
                per_target[tag] = {
                    "median_overall": med_overall,
                    "delta_overall": med_overall - base_overall,
                    "median_benches": med_benches,
                    "delta_benches": {
                        k: v - base_benches.get(k, 0.0) for k, v in med_benches.items()
                    },
                    "runs": runs,
                }
            summary["results"][str(perturb_name)] = per_target
            write_json(run_dir / "summary.json", summary)

    import pandas as pd

    rows = []
    for p_name, targets_dict in summary["results"].items():
        for t, v in targets_dict.items():
            rows.append(
                {
                    "type": p_name,
                    "target": t,
                    "metric": "overall",
                    "median": v["median_overall"],
                    "delta": v["delta_overall"],
                }
            )
            for b, m in dict(v.get("median_benches", {})).items():
                rows.append(
                    {
                        "type": p_name,
                        "target": t,
                        "metric": b,
                        "median": m,
                        "delta": float(v.get("delta_benches", {}).get(b, 0.0)),
                    }
                )
    pd.DataFrame(rows).to_csv(
        ensure_artifacts(run_dir).tables_dir / "perturb_summary.csv", index=False
    )
    logger.info("扰动实验（InternVL2）完成：%s", run_dir)
