from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prepeft.plot.tables import _extract_mmstar_metrics  # 复用论文口径的 MMStar 指标抽取
from prepeft.utils.corr import (
    bootstrap_ci,
    bootstrap_ci_idx,
    kendall_tau_b,
    ols_r2,
    ols_residuals,
    permutation_p_value,
    spearman_permutation_p_value,
    spearmanr,
)
from prepeft.utils.io import (
    ensure_artifacts,
    load_yaml_with_inherits,
    write_config_snapshot,
    write_json,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CorrRow:
    backbone: str
    method: str
    bench: str
    perturb: str
    n_layers: int
    spearman_rho: float
    spearman_ci_low: float
    spearman_ci_high: float
    spearman_p_perm: float
    kendall_tau: float
    kendall_ci_low: float
    kendall_ci_high: float


@dataclass(frozen=True)
class ControlRow:
    backbone: str
    method: str
    bench: str
    perturb: str
    n_layers: int
    controls: str
    delta_r2: float
    delta_r2_ci_low: float
    delta_r2_ci_high: float
    delta_r2_p_perm: float
    partial_spearman: float
    partial_spearman_ci_low: float
    partial_spearman_ci_high: float
    partial_spearman_p_perm: float


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _must(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(str(path))
    return path


def _mean_qkv_metrics(norm_csv: Path, *, kinds: list[str], metrics: list[str]) -> pd.DataFrame:
    df = pd.read_csv(norm_csv)
    df = df[df["kind"].isin(list(kinds))].copy()
    if df.empty:
        raise ValueError(f"qkv_metrics_norm.csv 过滤 kind={kinds} 后为空：{norm_csv}")
    out = df.groupby("layer", as_index=False)[metrics].mean(numeric_only=True)
    return out


def _parse_peft_deltas(
    *,
    peft_root: Path,
    backbone: str,
    method: str,
    seed: str,
    lr: str,
    benches: list[str],
) -> dict[int, dict[str, float]]:
    """
    从 Stage0 逐层 PEFT 产物中抽取逐层增益 Δ：
    - 输入是 <peft_root>/<backbone>/<method>/seed*/lr*/layer*/summary.json
    - 每个 summary.json 内包含 {base:{benches}, results:{layer:[{eval:{benches}}]}}
    """
    method_dir = peft_root / backbone / method / f"seed{seed}" / f"lr{lr}"
    if not method_dir.exists():
        raise FileNotFoundError(f"未找到逐层 PEFT 目录：{method_dir}")

    out: dict[int, dict[str, float]] = {}
    for sp in sorted(method_dir.glob("layer*/summary.json")):
        layer_name = sp.parent.name.removeprefix("layer")
        if not layer_name.isdigit():
            continue
        layer = int(layer_name)
        s = _load_json(sp)
        base = dict(s.get("base") or {})
        base_benches = dict(base.get("benches") or {})
        results = dict(s.get("results") or {})
        runs = list(results.get(str(layer)) or [])
        if not runs:
            continue
        eval_sum = dict(runs[0].get("eval") or {})
        eval_benches = dict(eval_sum.get("benches") or {})

        row: dict[str, float] = {}
        for b in benches:
            if b not in base_benches:
                continue
            if b not in eval_benches:
                # 逐层 PEFT 若未评测该 bench，则不产出该列，避免误用 0 填充。
                continue
            b0 = float(dict(base_benches.get(b) or {}).get("acc", 0.0))
            b1 = float(dict(eval_benches.get(b) or {}).get("acc", 0.0))
            row[b] = b1 - b0
        # 额外：MMStar 子能力（用于补“≥5/7”统计口径；以论文 key 命名）
        mm0 = _extract_mmstar_metrics({"benches": base_benches})
        mm1 = _extract_mmstar_metrics(eval_sum)
        for k in ["Overall", "CP", "FGP", "IR", "LR", "MA", "S&T"]:
            row[f"mmstar:{k}"] = float(mm1.get(k, 0.0)) - float(mm0.get(k, 0.0))

        out[layer] = row
    if not out:
        raise ValueError(f"未抽取到逐层 PEFT 结果：{method_dir}")
    return out


def _parse_peft_baselines(
    *,
    peft_root: Path,
    backbone: str,
    method: str,
    seed: str,
    lr: str,
    benches: list[str],
) -> dict[int, dict[str, float]]:
    """
    从 Stage0 逐层 PEFT 产物中抽取“训后 baseline”（不做差分）：
    - 输出用于在同一训后模型上计算 R_trained（perturbed - trained）。
    - 返回：layer -> bench/value（含 mmstar 子能力的绝对值）
    """
    method_dir = peft_root / backbone / method / f"seed{seed}" / f"lr{lr}"
    if not method_dir.exists():
        raise FileNotFoundError(f"未找到逐层 PEFT 目录：{method_dir}")

    out: dict[int, dict[str, float]] = {}
    for sp in sorted(method_dir.glob("layer*/summary.json")):
        layer_name = sp.parent.name.removeprefix("layer")
        if not layer_name.isdigit():
            continue
        layer = int(layer_name)
        s = _load_json(sp)
        results = dict(s.get("results") or {})
        runs = list(results.get(str(layer)) or [])
        if not runs:
            continue
        eval_sum = dict(runs[0].get("eval") or {})
        eval_benches = dict(eval_sum.get("benches") or {})

        row: dict[str, float] = {}
        for b in benches:
            if b not in eval_benches:
                continue
            row[b] = float(dict(eval_benches.get(b) or {}).get("acc", 0.0))

        mm1 = _extract_mmstar_metrics(eval_sum)
        for k in ["Overall", "CP", "FGP", "IR", "LR", "MA", "S&T"]:
            row[f"mmstar:{k}"] = float(mm1.get(k, 0.0))

        out[layer] = row
    if not out:
        raise ValueError(f"未抽取到逐层 PEFT baseline：{method_dir}")
    return out


def _merge_perturb_layerwise_summaries(run_dirs: list[Path]) -> dict[str, Any]:
    """
    合并多个 layerwise summary（按 layers 分段跑出来的）为一个 summary 结构。
    只保留 base 与 results，供下游抽取。
    """
    if not run_dirs:
        raise ValueError("run_dirs 不能为空")
    merged: dict[str, Any] = {}
    for rd in run_dirs:
        sp = _must(Path(rd) / "summary.json")
        s = _load_json(sp)
        if not merged:
            merged = s
            continue
        # base / types 等必须一致（否则口径混了）
        for k in ["mode", "types", "type_strengths"]:
            if str(merged.get(k)) != str(s.get(k)):
                raise ValueError(f"无法合并：字段 {k} 不一致：{rd}")
        for t, obj in dict(s.get("results") or {}).items():
            merged.setdefault("results", {}).setdefault(t, {})
            for layer, v in dict(obj or {}).items():
                if layer in merged["results"][t]:
                    raise ValueError(f"无法合并：重复 layer={layer} type={t}：{rd}")
                merged["results"][t][layer] = v
    return merged


def _parse_perturb_deltas(
    *,
    perturb_run_dirs: list[Path],
    perturb_types: list[str],
    benches: list[str],
    r_relative_to: str = "base",
    trained_baseline_by_layer: dict[int, dict[str, float]] | None = None,
) -> dict[str, dict[int, dict[str, float]]]:
    """
    抽取逐层扰动鲁棒性 R。

    - r_relative_to="base"：论文口径（perturbed - base）
    - r_relative_to="trained"：训后口径（perturbed - trained），其中 trained baseline
      来自 Stage0 逐层 PEFT 的 eval

    返回：type -> layer -> bench -> delta
    """
    merged = _merge_perturb_layerwise_summaries(perturb_run_dirs)
    base = dict(merged.get("base") or {})
    base_benches = dict(base.get("benches") or {})
    base_mm = _extract_mmstar_metrics({"benches": base_benches})

    results = dict(merged.get("results") or {})
    out: dict[str, dict[int, dict[str, float]]] = {}
    for t in perturb_types:
        obj = dict(results.get(t) or {})
        if not obj:
            continue
        out[t] = {}
        for layer_str, v in obj.items():
            if not str(layer_str).isdigit():
                continue
            layer = int(layer_str)
            row: dict[str, float] = {}
            runs = list(dict(v or {}).get("runs") or [])
            if r_relative_to == "trained":
                if trained_baseline_by_layer is None:
                    raise ValueError("r_relative_to='trained' 但未提供 trained_baseline_by_layer")
                if layer not in trained_baseline_by_layer:
                    # 缺少该层的训后 baseline：跳过，避免误用 0
                    continue
                base_row = trained_baseline_by_layer[layer]
                med_benches = dict(v or {}).get("median_benches") or {}
                for b in benches:
                    if (b not in med_benches) or (b not in base_row):
                        continue
                    row[b] = float(med_benches.get(b, 0.0)) - float(base_row.get(b, 0.0))
                if runs:
                    mm1 = _extract_mmstar_metrics(dict(runs[0].get("eval") or {}))
                    for k in ["Overall", "CP", "FGP", "IR", "LR", "MA", "S&T"]:
                        key = f"mmstar:{k}"
                        if key not in base_row:
                            continue
                        row[key] = float(mm1.get(k, 0.0)) - float(base_row.get(key, 0.0))
            else:
                dv = dict(v or {}).get("delta_benches") or {}
                for b in benches:
                    if b not in dv:
                        continue
                    row[b] = float(dv.get(b, 0.0))
                # 额外：MMStar 子能力（从 runs[0].eval 中抽）
                if runs:
                    mm1 = _extract_mmstar_metrics(dict(runs[0].get("eval") or {}))
                    for k in ["Overall", "CP", "FGP", "IR", "LR", "MA", "S&T"]:
                        row[f"mmstar:{k}"] = float(mm1.get(k, 0.0)) - float(base_mm.get(k, 0.0))
            out[t][layer] = row
    return out


def run_stats_corr(config_path: str, run_dir: Path) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    c = dict(cfg.get("corr") or {})
    benches: list[str] = list(c.get("benches") or [])
    if not benches:
        benches = [
            "mmstar",
            "chartqa",
            "ocr_vqa",
            "hallusionbench",
            "scienceqa",
            "realworldqa",
            "mmbench",
        ]
    perturb_types: list[str] = list(c.get("perturb_types") or ["act_noise", "path_noise"])
    r_relative_to = str(c.get("r_relative_to", c.get("r_relative", "base"))).strip().lower()
    if r_relative_to not in {"base", "trained"}:
        raise ValueError("corr.r_relative_to 只能是 'base' 或 'trained'")
    aggregate_methods = bool(c.get("aggregate_methods", False))

    stats_cfg = dict(c.get("stats") or {})
    n_boot = int(stats_cfg.get("n_boot", 2000))
    n_perm = int(stats_cfg.get("n_perm", 10000))
    n_perm_control = int(stats_cfg.get("n_perm_control", 2000))
    seed = int(stats_cfg.get("seed", 1234))

    ctrl_cfg = dict(c.get("controls") or {})
    ctrl_kinds: list[str] = list(ctrl_cfg.get("qkv_metric_kinds") or ["q", "k", "v"])
    ctrl_metrics: list[str] = list(ctrl_cfg.get("use_metrics") or ["fro", "cond"])

    backbones = dict(c.get("backbones") or {})
    if not backbones:
        raise ValueError("corr.backbones 不能为空（需指定两种 backbone 的输入路径）")

    all_corr: list[CorrRow] = []
    all_ctrl: list[ControlRow] = []

    for bb_name, bb in backbones.items():
        bb = dict(bb or {})
        peft_root = Path(str(bb["peft_root"])).expanduser().resolve()
        methods = list(bb.get("peft_methods") or [])
        if not methods:
            raise ValueError(f"{bb_name} 缺少 peft_methods")
        peft_seed = str(bb.get("peft_seed", "2234"))
        peft_lr = str(bb.get("peft_lr", "4e-5"))

        perturb_run_dirs_by_method_cfg = dict(bb.get("perturb_layerwise_run_dirs_by_method") or {})
        perturb_run_dirs_default = [
            Path(str(x)).expanduser().resolve()
            for x in list(bb.get("perturb_layerwise_run_dirs") or [])
        ]
        if (not perturb_run_dirs_default) and (not perturb_run_dirs_by_method_cfg):
            raise ValueError(
                f"{bb_name} 缺少 perturb 输入：请提供 perturb_layerwise_run_dirs 或 "
                "perturb_layerwise_run_dirs_by_method"
            )
        qkv_norm_csv = Path(str(bb["qkv_metrics_norm_csv"])).expanduser().resolve()

        logger.info("加载 controls：%s", qkv_norm_csv)
        df_ctrl = _mean_qkv_metrics(qkv_norm_csv, kinds=ctrl_kinds, metrics=ctrl_metrics)
        ctrl_by_layer = {
            int(r["layer"]): np.array([float(r[m]) for m in ctrl_metrics], dtype=float)
            for r in df_ctrl.to_dict("records")
        }

        perturb_common: dict[str, dict[int, dict[str, float]]] | None = None
        if (not perturb_run_dirs_by_method_cfg) and (r_relative_to == "base"):
            logger.info("加载 perturb layerwise：%s", [str(x) for x in perturb_run_dirs_default])
            perturb_common = _parse_perturb_deltas(
                perturb_run_dirs=perturb_run_dirs_default,
                perturb_types=perturb_types,
                benches=benches,
                r_relative_to="base",
            )

        pooled: dict[tuple[str, str], dict[str, list[Any]]] = {}

        for method in methods:
            method_perturb_run_dirs = perturb_run_dirs_default
            if perturb_run_dirs_by_method_cfg:
                if str(method) not in perturb_run_dirs_by_method_cfg:
                    raise ValueError(
                        f"{bb_name} 缺少 method={method} 的 "
                        "perturb_layerwise_run_dirs_by_method 配置"
                    )
                method_perturb_run_dirs = [
                    Path(str(x)).expanduser().resolve()
                    for x in list(perturb_run_dirs_by_method_cfg[str(method)] or [])
                ]
                if not method_perturb_run_dirs:
                    raise ValueError(f"{bb_name} method={method} 的 perturb run_dirs 为空")

            logger.info("加载 peft layerwise：%s/%s", bb_name, method)
            peft = _parse_peft_deltas(
                peft_root=peft_root,
                backbone=str(bb.get("peft_backbone_dirname") or bb_name),
                method=str(method),
                seed=peft_seed,
                lr=peft_lr,
                benches=benches,
            )
            peft_baselines: dict[int, dict[str, float]] | None = None
            if r_relative_to == "trained":
                peft_baselines = _parse_peft_baselines(
                    peft_root=peft_root,
                    backbone=str(bb.get("peft_backbone_dirname") or bb_name),
                    method=str(method),
                    seed=peft_seed,
                    lr=peft_lr,
                    benches=benches,
                )

            perturb = perturb_common
            if perturb is None:
                logger.info(
                    "加载 perturb layerwise（%s/%s）：%s",
                    bb_name,
                    method,
                    [str(x) for x in method_perturb_run_dirs],
                )
                perturb = _parse_perturb_deltas(
                    perturb_run_dirs=method_perturb_run_dirs,
                    perturb_types=perturb_types,
                    benches=benches,
                    r_relative_to=r_relative_to,
                    trained_baseline_by_layer=peft_baselines,
                )

            for pert in perturb_types:
                if pert not in perturb:
                    continue
                for bench in [
                    *benches,
                    "mmstar:Overall",
                    "mmstar:CP",
                    "mmstar:FGP",
                    "mmstar:IR",
                    "mmstar:LR",
                    "mmstar:MA",
                    "mmstar:S&T",
                ]:
                    # 对齐 layers
                    layers_all = sorted(set(peft.keys()) & set(perturb[pert].keys()))
                    layers = [
                        L for L in layers_all if (bench in peft[L]) and (bench in perturb[pert][L])
                    ]
                    if not layers:
                        continue
                    d = np.array([float(peft[L][bench]) for L in layers], dtype=float)
                    r = np.array([float(perturb[pert][L][bench]) for L in layers], dtype=float)

                    # 若无变化（全相等），Spearman/Kendall 无定义：直接跳过
                    if float(np.std(d)) == 0.0 or float(np.std(r)) == 0.0:
                        continue

                    if aggregate_methods:
                        pooled.setdefault((str(pert), str(bench)), {"layers": [], "d": [], "r": []})
                        pooled[(str(pert), str(bench))]["layers"].extend(list(layers))
                        pooled[(str(pert), str(bench))]["d"].extend([float(x) for x in d.tolist()])
                        pooled[(str(pert), str(bench))]["r"].extend([float(x) for x in r.tolist()])

                    rho = float(spearmanr(d, r))
                    rho_ci = bootstrap_ci(spearmanr, d, r, n_boot=n_boot, seed=seed)
                    rho_p = spearman_permutation_p_value(
                        d, r, n_perm=n_perm, seed=seed, alternative="greater"
                    )

                    tau = float(kendall_tau_b(d, r))
                    tau_ci = bootstrap_ci(kendall_tau_b, d, r, n_boot=n_boot, seed=seed)

                    all_corr.append(
                        CorrRow(
                            backbone=str(bb_name),
                            method=str(method),
                            bench=str(bench),
                            perturb=str(pert),
                            n_layers=int(len(layers)),
                            spearman_rho=rho,
                            spearman_ci_low=float(rho_ci[0]),
                            spearman_ci_high=float(rho_ci[1]),
                            spearman_p_perm=rho_p,
                            kendall_tau=tau,
                            kendall_ci_low=float(tau_ci[0]),
                            kendall_ci_high=float(tau_ci[1]),
                        )
                    )

                    # 控制共线（layer_index + qkv metrics）
                    ctrl_rows = []
                    ok = True
                    for L in layers:
                        if L not in ctrl_by_layer:
                            ok = False
                            break
                        ctrl_rows.append(ctrl_by_layer[L])
                    if not ok:
                        continue
                    ctrl_mat = np.vstack(ctrl_rows)
                    layer_index = np.array(layers, dtype=float).reshape(-1, 1)
                    controls = np.concatenate([layer_index, ctrl_mat], axis=1)

                    # 控制共线的统计量需要对 controls 同步重采样，否则 bootstrap CI 会失真。
                    d_res = ols_residuals(d, controls)
                    r_res = ols_residuals(r, controls)
                    dr2_obs = float(ols_r2(d_res, r_res.reshape(-1, 1)))
                    ps_obs = float(spearmanr(d_res, r_res))

                    d0 = d
                    r0 = r
                    controls0 = controls

                    def _dr2_idx(
                        idx: np.ndarray,
                        *,
                        d: np.ndarray = d0,
                        r: np.ndarray = r0,
                        controls: np.ndarray = controls0,
                    ) -> float:
                        dd = d[idx]
                        rr = r[idx]
                        cc = controls[idx]
                        dd_res = ols_residuals(dd, cc)
                        rr_res = ols_residuals(rr, cc)
                        return float(ols_r2(dd_res, rr_res.reshape(-1, 1)))

                    def _ps_idx(
                        idx: np.ndarray,
                        *,
                        d: np.ndarray = d0,
                        r: np.ndarray = r0,
                        controls: np.ndarray = controls0,
                    ) -> float:
                        dd = d[idx]
                        rr = r[idx]
                        cc = controls[idx]
                        dd_res = ols_residuals(dd, cc)
                        rr_res = ols_residuals(rr, cc)
                        return float(spearmanr(dd_res, rr_res))

                    dr2_ci = bootstrap_ci_idx(_dr2_idx, n=int(d.size), n_boot=n_boot, seed=seed)
                    ps_ci = bootstrap_ci_idx(_ps_idx, n=int(d.size), n_boot=n_boot, seed=seed)

                    # 置换检验按 partial 的常用口径：对残差做置换，避免破坏 controls 的结构。
                    def _r2_stat(x: np.ndarray, y: np.ndarray) -> float:
                        return float(ols_r2(x, y.reshape(-1, 1)))

                    dr2_p = permutation_p_value(
                        _r2_stat,
                        d_res,
                        r_res,
                        n_perm=n_perm_control,
                        seed=seed,
                        alternative="greater",
                    )
                    ps_p = permutation_p_value(
                        spearmanr,
                        d_res,
                        r_res,
                        n_perm=n_perm_control,
                        seed=seed,
                        alternative="greater",
                    )

                    all_ctrl.append(
                        ControlRow(
                            backbone=str(bb_name),
                            method=str(method),
                            bench=str(bench),
                            perturb=str(pert),
                            n_layers=int(len(layers)),
                            controls="layer_index+" + "+".join(ctrl_metrics),
                            delta_r2=float(dr2_obs),
                            delta_r2_ci_low=float(dr2_ci[0]),
                            delta_r2_ci_high=float(dr2_ci[1]),
                            delta_r2_p_perm=float(dr2_p),
                            partial_spearman=float(ps_obs),
                            partial_spearman_ci_low=float(ps_ci[0]),
                            partial_spearman_ci_high=float(ps_ci[1]),
                            partial_spearman_p_perm=float(ps_p),
                        )
                    )

        # 聚合：跨方法（把每个 method 的 layer 点拼起来）
        if aggregate_methods:
            for pert in perturb_types:
                for bench in [
                    *benches,
                    "mmstar:Overall",
                    "mmstar:CP",
                    "mmstar:FGP",
                    "mmstar:IR",
                    "mmstar:LR",
                    "mmstar:MA",
                    "mmstar:S&T",
                ]:
                    key = (str(pert), str(bench))
                    if key not in pooled:
                        continue
                    layers = [int(x) for x in pooled[key]["layers"]]
                    d = np.array([float(x) for x in pooled[key]["d"]], dtype=float)
                    r = np.array([float(x) for x in pooled[key]["r"]], dtype=float)
                    if d.size == 0 or r.size == 0:
                        continue
                    if float(np.std(d)) == 0.0 or float(np.std(r)) == 0.0:
                        continue

                    rho = float(spearmanr(d, r))
                    rho_ci = bootstrap_ci(spearmanr, d, r, n_boot=n_boot, seed=seed)
                    rho_p = spearman_permutation_p_value(
                        d, r, n_perm=n_perm, seed=seed, alternative="greater"
                    )

                    tau = float(kendall_tau_b(d, r))
                    tau_ci = bootstrap_ci(kendall_tau_b, d, r, n_boot=n_boot, seed=seed)

                    all_corr.append(
                        CorrRow(
                            backbone=str(bb_name),
                            method="__all__",
                            bench=str(bench),
                            perturb=str(pert),
                            n_layers=int(len(layers)),
                            spearman_rho=rho,
                            spearman_ci_low=float(rho_ci[0]),
                            spearman_ci_high=float(rho_ci[1]),
                            spearman_p_perm=rho_p,
                            kendall_tau=tau,
                            kendall_ci_low=float(tau_ci[0]),
                            kendall_ci_high=float(tau_ci[1]),
                        )
                    )

                    ctrl_rows = []
                    ok = True
                    for L in layers:
                        if L not in ctrl_by_layer:
                            ok = False
                            break
                        ctrl_rows.append(ctrl_by_layer[L])
                    if not ok:
                        continue
                    ctrl_mat = np.vstack(ctrl_rows)
                    layer_index = np.array(layers, dtype=float).reshape(-1, 1)
                    controls = np.concatenate([layer_index, ctrl_mat], axis=1)

                    d_res = ols_residuals(d, controls)
                    r_res = ols_residuals(r, controls)
                    dr2_obs = float(ols_r2(d_res, r_res.reshape(-1, 1)))
                    ps_obs = float(spearmanr(d_res, r_res))

                    d0 = d
                    r0 = r
                    controls0 = controls

                    def _dr2_idx(
                        idx: np.ndarray,
                        *,
                        d: np.ndarray = d0,
                        r: np.ndarray = r0,
                        controls: np.ndarray = controls0,
                    ) -> float:
                        dd = d[idx]
                        rr = r[idx]
                        cc = controls[idx]
                        dd_res = ols_residuals(dd, cc)
                        rr_res = ols_residuals(rr, cc)
                        return float(ols_r2(dd_res, rr_res.reshape(-1, 1)))

                    def _ps_idx(
                        idx: np.ndarray,
                        *,
                        d: np.ndarray = d0,
                        r: np.ndarray = r0,
                        controls: np.ndarray = controls0,
                    ) -> float:
                        dd = d[idx]
                        rr = r[idx]
                        cc = controls[idx]
                        dd_res = ols_residuals(dd, cc)
                        rr_res = ols_residuals(rr, cc)
                        return float(spearmanr(dd_res, rr_res))

                    dr2_ci = bootstrap_ci_idx(_dr2_idx, n=int(d.size), n_boot=n_boot, seed=seed)
                    ps_ci = bootstrap_ci_idx(_ps_idx, n=int(d.size), n_boot=n_boot, seed=seed)

                    def _r2_stat(x: np.ndarray, y: np.ndarray) -> float:
                        return float(ols_r2(x, y.reshape(-1, 1)))

                    dr2_p = permutation_p_value(
                        _r2_stat,
                        d_res,
                        r_res,
                        n_perm=n_perm_control,
                        seed=seed,
                        alternative="greater",
                    )
                    ps_p = permutation_p_value(
                        spearmanr,
                        d_res,
                        r_res,
                        n_perm=n_perm_control,
                        seed=seed,
                        alternative="greater",
                    )

                    all_ctrl.append(
                        ControlRow(
                            backbone=str(bb_name),
                            method="__all__",
                            bench=str(bench),
                            perturb=str(pert),
                            n_layers=int(len(layers)),
                            controls="layer_index+" + "+".join(ctrl_metrics),
                            delta_r2=float(dr2_obs),
                            delta_r2_ci_low=float(dr2_ci[0]),
                            delta_r2_ci_high=float(dr2_ci[1]),
                            delta_r2_p_perm=float(dr2_p),
                            partial_spearman=float(ps_obs),
                            partial_spearman_ci_low=float(ps_ci[0]),
                            partial_spearman_ci_high=float(ps_ci[1]),
                            partial_spearman_p_perm=float(ps_p),
                        )
                    )
    corr_df = pd.DataFrame([asdict(x) for x in all_corr]).sort_values(
        ["backbone", "method", "bench", "perturb"]
    )
    ctrl_df = pd.DataFrame([asdict(x) for x in all_ctrl]).sort_values(
        ["backbone", "method", "bench", "perturb"]
    )

    corr_csv = artifacts.tables_dir / "corr_spearman_kendall.csv"
    ctrl_csv = artifacts.tables_dir / "corr_control_collinearity.csv"
    corr_df.to_csv(corr_csv, index=False)
    ctrl_df.to_csv(ctrl_csv, index=False)

    # 轻量报告：便于直接复制到论文附录/回复审稿
    report_md = run_dir / "report.md"
    lines: list[str] = []
    lines.append("# E7 逐层相关性统计（Δ vs R）")
    lines.append("")
    lines.append(f"- run_dir：`{run_dir}`")
    lines.append(f"- corr：`{corr_csv}`")
    lines.append(f"- control：`{ctrl_csv}`")
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("- Δ：逐层 PEFT 相对 base 的分数增益")
    if r_relative_to == "trained":
        lines.append(
            "- R：逐层扰动后相对该层“训后模型”的分数变化（perturbed - trained；越接近 0 越鲁棒）"
        )
    else:
        lines.append("- R：逐层扰动后相对 base 的分数变化（越接近 0 越鲁棒）")
    lines.append("- p 值：随机打乱层标签置换检验；单侧 H1: ρ>0（与你的主张方向一致）")
    lines.append("- 共线控制：`layer_index + mean(qkv_fro) + mean(qkv_cond)`")
    if aggregate_methods:
        lines.append("- 聚合：额外输出 `method=__all__`（跨方法拼接）的总体相关性")
    lines.append("")
    lines.append("## 快速摘录（mmstar:Overall）")
    lines.append("")
    keep = corr_df[corr_df["bench"] == "mmstar:Overall"].copy()
    keep = keep.sort_values(["backbone", "method", "perturb"])
    for r in keep.to_dict("records"):
        lines.append(
            f"- {r['backbone']} {r['method']} {r['perturb']}: "
            f"rho={r['spearman_rho']:.3f} p={r['spearman_p_perm']:.3g} "
            f"(CI [{r['spearman_ci_low']:.3f},{r['spearman_ci_high']:.3f}])"
        )
    lines.append("")
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "config": str(Path(config_path).expanduser().resolve()),
        "corr_csv": str(corr_csv),
        "control_csv": str(ctrl_csv),
        "n_rows_corr": int(corr_df.shape[0]),
        "n_rows_control": int(ctrl_df.shape[0]),
        "report_md": str(report_md),
        "notes": [
            "置换检验按你的确认：只做“随机打乱层标签”的负对照（不做非 QKV 注入）。",
            "由于来不及补 3 trials，本统计默认对“层”做 bootstrap CI，并对“层标签置换”做 p 值。",
            "Spearman/partial Spearman 的 p 值使用单侧检验 H1: rho>0（与你的主张方向一致）。",
        ],
    }
    write_json(run_dir / "summary.json", summary)
    logger.info("相关性统计完成：%s", run_dir)
