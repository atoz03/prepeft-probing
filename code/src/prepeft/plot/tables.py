from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from prepeft.utils.io import ensure_artifacts, load_yaml_with_inherits, write_config_snapshot
from prepeft.utils.stats import median

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(acc: float, *, decimals: int) -> float:
    """把 accuracy(0~1) 转为百分数，并按 decimals 四舍五入。"""
    return round(float(acc) * 100.0, int(decimals))


def _fmt_cell(value_pct: float, base_pct: float, *, decimals: int) -> str:
    """
    输出与论文表格一致的“数值 + 上下标变化量”格式：
    - 下降：v$_{\\downarrow\\text{d}}$
    - 上升：v$_{\\uparrow\\text{d}}$
    - 不变：v$_{\\text{0.0}}$ / v$_{\\text{0.00}}$
    """
    v = float(value_pct)
    b = float(base_pct)
    d = v - b
    ad = abs(d)
    if round(ad, int(decimals)) == 0:
        zeros = "0" * max(0, int(decimals))
        tag = "0" if int(decimals) == 0 else f"0.{zeros}"
        return f"{v:.{decimals}f}$_{{\\text{{{tag}}}}}$"
    arrow = "\\uparrow" if d > 0 else "\\downarrow"
    return f"{v:.{decimals}f}$_{{{arrow}\\text{{{ad:.{decimals}f}}}}}$"


def _best_worst_indices(values: list[float]) -> tuple[set[int], set[int]]:
    if not values:
        return set(), set()
    mx = max(values)
    mn = min(values)
    best = {i for i, v in enumerate(values) if v == mx}
    worst = {i for i, v in enumerate(values) if v == mn}
    return best, worst


def _segment_order_key(tag: str) -> tuple[int, int]:
    """segmented 的 target 通常是 '0-7' / '8-15' / ...，用于排序。"""
    parts = str(tag).split("-", 1)
    try:
        s = int(parts[0])
        e = int(parts[1]) if len(parts) > 1 else s
        return s, e
    except Exception:  # noqa: BLE001
        return 10**9, 10**9


def _segment_name_by_index(i: int) -> str:
    if i == 0:
        return "Shallow"
    if i == 1:
        return "Medium"
    if i == 2:
        return "Deep"
    return f"Part{i}"


def _get_benches(eval_summary: dict[str, Any]) -> dict[str, Any]:
    return dict(eval_summary.get("benches") or {})


def _norm_key(s: str) -> str:
    return str(s).strip().lower().replace("&", "and").replace("-", " ")


def _extract_mmstar_metrics(eval_summary: dict[str, Any]) -> dict[str, float]:
    """
    从 eval_summary 里抽取 MMStar 的 Overall 与 6 个子能力。
    依赖 eval.runner 把 meta.category 聚合到 acc_by_category。
    """
    benches = _get_benches(eval_summary)
    mm = dict(benches.get("mmstar") or {})
    overall = float(mm.get("acc", 0.0))

    by_cat = dict(mm.get("acc_by_category") or {})
    if not by_cat:
        by_cat = dict(mm.get("acc_by_l2_category") or {})

    mapped: dict[str, float] = {}
    for k, v in by_cat.items():
        mapped[_norm_key(str(k))] = float(v)

    def pick(*keys: str) -> float:
        for k in keys:
            kk = _norm_key(k)
            if kk in mapped:
                return float(mapped[kk])
        return 0.0

    return {
        "Overall": overall,
        "CP": pick("coarse perception"),
        "FGP": pick("fine-grained perception", "fine grained perception"),
        "IR": pick("instance reasoning"),
        "LR": pick("logical reasoning"),
        "MA": pick("math"),
        "S&T": pick("science and technology", "science & technology"),
    }


def _extract_6bench_metrics(eval_summary: dict[str, Any]) -> dict[str, float]:
    benches = _get_benches(eval_summary)
    out = {}
    for k in ["chartqa", "hallusionbench", "mmbench", "ocr_vqa", "realworldqa", "scienceqa"]:
        out[k] = float(dict(benches.get(k) or {}).get("acc", 0.0))
    return out


def _median_of_runs(runs: list[dict[str, Any]], extractor, keys: list[str]) -> dict[str, float]:
    rows = [extractor(dict(r.get("eval") or {})) for r in runs]
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(x.get(k, 0.0)) for x in rows]
        out[k] = float(median(vals)) if vals else 0.0
    return out


def export_tables_from_peft_layerwise(summary: dict[str, Any], out_dir: Path) -> None:
    """
    兼容旧功能：从 peft.layerwise 的 summary.json 导出 CSV（用于复核）。
    """
    base = dict(summary.get("base") or {})
    base_benches = dict(base.get("benches") or {})
    bench_names = list(sorted(base_benches.keys()))
    base_acc = {b: float(dict(base_benches[b]).get("acc", 0.0)) for b in bench_names}

    rows: list[dict[str, Any]] = []
    for layer_str, runs in dict(summary.get("results") or {}).items():
        by_bench: dict[str, list[float]] = {}
        for r in list(runs or []):
            benches = _get_benches(dict(r.get("eval") or {}))
            for b, s in benches.items():
                by_bench.setdefault(str(b), []).append(float(dict(s).get("acc", 0.0)))
        med = {b: float(median(v)) for b, v in by_bench.items()}
        for b in bench_names:
            v = float(med.get(b, 0.0))
            rows.append(
                {
                    "layer": int(layer_str),
                    "bench": b,
                    "acc_median": v,
                    "delta": v - float(base_acc.get(b, 0.0)),
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["layer", "bench"]).to_csv(
        out_dir / "peft_layerwise_bench_median.csv", index=False
    )


def export_tables_from_perturb_segmented(summary: dict[str, Any], out_dir: Path) -> None:
    """
    从 perturb.run（mode=segmented）的 summary.json 导出论文主表：
    - `tab_main_mmstar_part.tex` -> experiments.tex: tab:main:mmstar_part
    - `tab_main_bench_part.tex`  -> experiments.tex: tab:main:bench_part
    """
    if str(summary.get("mode", "")).lower() != "segmented":
        raise ValueError("export_tables_from_perturb_segmented 需要 mode=segmented 的 summary.json")

    base = dict(summary.get("base") or {})
    base_mm = _extract_mmstar_metrics(base)
    base_bench = _extract_6bench_metrics(base)

    results = dict(summary.get("results") or {})
    segments = sorted(
        {t for v in results.values() for t in dict(v or {}).keys()}, key=_segment_order_key
    )
    if not segments:
        raise ValueError("未发现 segmented targets（summary.results.*.keys 为空）")

    # 论文主表：2 位小数
    dec = 2

    # 论文里的顺序与符号（用于标注“同一扰动下，同一列最优 segment”）
    p_order = [
        ("path_noise", "PathNoise", "\\spadesuit"),
        ("act_noise", "ActNoise", "\\clubsuit"),
        ("add_noise", "AddNoise", "\\heartsuit"),
        ("mul_noise", "MulNoise", "\\diamondsuit"),
    ]

    mm_keys = ["Overall", "CP", "FGP", "IR", "LR", "MA", "S&T"]
    bench_cols = [
        ("chartqa", "CQA"),
        ("hallusionbench", "HB"),
        ("mmbench", "MMB"),
        ("ocr_vqa", "OCRVQA"),
        ("realworldqa", "RWQA"),
        ("scienceqa", "SQA"),
    ]

    # (type, seg) -> median metrics
    mm_vals: dict[str, dict[str, dict[str, float]]] = {}
    bench_vals: dict[str, dict[str, dict[str, float]]] = {}
    for p, _disp, _sym in p_order:
        mm_vals[p] = {}
        bench_vals[p] = {}
        for seg in segments:
            seg_obj = dict(dict(results.get(p) or {}).get(seg) or {})
            runs = list(seg_obj.get("runs") or [])
            mm_vals[p][seg] = _median_of_runs(runs, _extract_mmstar_metrics, mm_keys)
            bench_vals[p][seg] = _median_of_runs(
                runs, _extract_6bench_metrics, [k for k, _ in bench_cols]
            )

    # suit 标记：对每个 (type, metric)，在 segments 里取最大值所在 seg
    mm_suit: dict[tuple[str, str, str], str] = {}
    bench_suit: dict[tuple[str, str, str], str] = {}
    for p, _disp, sym in p_order:
        for metric in mm_keys:
            best_seg = max(segments, key=lambda s: float(mm_vals[p][s].get(metric, 0.0)))
            mm_suit[(p, best_seg, metric)] = sym
        for metric, _abbr in bench_cols:
            best_seg = max(segments, key=lambda s: float(bench_vals[p][s].get(metric, 0.0)))
            bench_suit[(p, best_seg, metric)] = sym

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- MMStar segmented（tab:main:mmstar_part） ---
    mm_lines = [
        "% Auto-generated by prepeft plot.tables (kind=perturb_segmented)",
        "\\begin{table*}[htbp]",
        "\\setlength{\\tabcolsep}{0.75mm}",
        "\\centering",
        (
            "\\caption{The performance scores on MMStar after applying perturbation to the "
            "shallow, medium, and deep parts. "
            "\\ensuremath{\\spadesuit}, \\ensuremath{\\clubsuit}, "
            "\\ensuremath{\\heartsuit}, and \\ensuremath{\\diamondsuit} represent the "
            "optimal performance of these four perturbations across different layers "
            "under the same metrics. \\ensuremath{\\downarrow} indicates the performance "
            "decline compared to the original model.}"
        ),
        "\\label{tab:main:mmstar_part}",
        "\\begin{tabular}{@{}ccccccccc@{}}",
        "\\toprule",
        "Layers & Perturbation & Overall & CP & FGP & IR & LR & MA & S\\&T \\\\ \\midrule",
    ]
    for seg_i, seg in enumerate(segments):
        s0, e0 = _segment_order_key(seg)
        seg_name = _segment_name_by_index(seg_i)
        seg_label = (
            "\\multicolumn{1}{c|}{\\multirow{4}{*}{"
            f"\\begin{{tabular}}[c]{{@{{}}c@{{}}}}{s0}-{e0}\\\\ ({seg_name})\\end{{tabular}}"
            "}}"
        )
        for row_i, (p, disp, _sym) in enumerate(p_order):
            mm = mm_vals[p][seg]
            cells: list[str] = []
            for metric in mm_keys:
                v = _pct(mm.get(metric, 0.0), decimals=dec)
                b = _pct(base_mm.get(metric, 0.0), decimals=dec)
                cell = _fmt_cell(v, b, decimals=dec)
                suit = mm_suit.get((p, seg, metric))
                if suit:
                    cell = f"${suit}${cell}"
                cells.append(cell)

            left = seg_label if row_i == 0 else "\\multicolumn{1}{c|}{}"
            mm_lines.append(
                f"{left} & \\multicolumn{{1}}{{c|}}{{{disp}}} & " + " & ".join(cells) + " \\\\"
            )
        if seg_i != len(segments) - 1:
            mm_lines.append("\\midrule")
    mm_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (out_dir / "tab_main_mmstar_part.tex").write_text("\n".join(mm_lines), encoding="utf-8")

    # CSV（便于核对）
    mm_csv_rows: list[dict[str, Any]] = []
    for seg in segments:
        for p, disp, _sym in p_order:
            row = {"segment": seg, "perturbation": disp}
            row.update({k: _pct(mm_vals[p][seg].get(k, 0.0), decimals=dec) for k in mm_keys})
            mm_csv_rows.append(row)
    pd.DataFrame(mm_csv_rows).to_csv(out_dir / "tab_main_mmstar_part.csv", index=False)

    # --- 6bench segmented（tab:main:bench_part） ---
    b_lines = [
        "% Auto-generated by prepeft plot.tables (kind=perturb_segmented)",
        "\\begin{table*}[htbp]",
        "\\setlength{\\belowcaptionskip}{0pt}",
        "\\setlength{\\tabcolsep}{0.75mm}",
        "\\centering",
        (
            "\\caption{The performance scores on ChartQA, HallusionBench, MMBench, OCRVQA, "
            "RealWorldQA, and ScienceQA after applying perturbation to the shallow, medium, "
            "and deep parts.}"
        ),
        "\\label{tab:main:bench_part}",
        "\\begin{tabular}{@{}cccccccc@{}}",
        "\\toprule",
        "Layers & Perturbation & CQA & HB & MMB & OCRVQA & RWQA & SQA \\\\ \\midrule",
    ]
    for seg_i, seg in enumerate(segments):
        s0, e0 = _segment_order_key(seg)
        seg_name = _segment_name_by_index(seg_i)
        seg_label = (
            "\\multicolumn{1}{c|}{\\multirow{4}{*}{"
            f"\\begin{{tabular}}[c]{{@{{}}c@{{}}}}{s0}-{e0}\\\\ ({seg_name})\\end{{tabular}}"
            "}}"
        )
        for row_i, (p, disp, _sym) in enumerate(p_order):
            vals = bench_vals[p][seg]
            cells = []
            for metric, _abbr in bench_cols:
                v = _pct(vals.get(metric, 0.0), decimals=dec)
                b = _pct(base_bench.get(metric, 0.0), decimals=dec)
                cell = _fmt_cell(v, b, decimals=dec)
                suit = bench_suit.get((p, seg, metric))
                if suit:
                    cell = f"${suit}${cell}"
                cells.append(cell)
            left = seg_label if row_i == 0 else "\\multicolumn{1}{c|}{}"
            b_lines.append(
                f"{left} & \\multicolumn{{1}}{{c|}}{{{disp}}} & " + " & ".join(cells) + " \\\\"
            )
        if seg_i != len(segments) - 1:
            b_lines.append("\\midrule")
    b_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (out_dir / "tab_main_bench_part.tex").write_text("\n".join(b_lines), encoding="utf-8")

    bench_csv_rows: list[dict[str, Any]] = []
    for seg in segments:
        for p, disp, _sym in p_order:
            row = {"segment": seg, "perturbation": disp}
            row.update(
                {abbr: _pct(bench_vals[p][seg].get(k, 0.0), decimals=dec) for k, abbr in bench_cols}
            )
            bench_csv_rows.append(row)
    pd.DataFrame(bench_csv_rows).to_csv(out_dir / "tab_main_bench_part.csv", index=False)


def export_tables_from_perturb_layerwise(summary: dict[str, Any], out_dir: Path) -> None:
    """
    从 perturb.run（mode=layerwise）的 summary.json 导出论文逐层表：
    - `tab_main_mmstar_layer_noise.tex` -> experiments.tex: tab:main:mmstar_layer_noise
    - `tab_main_bench_layer_noise.tex`  -> methodology.tex: tab:main:bench_layer_noise
    """
    if str(summary.get("mode", "")).lower() != "layerwise":
        raise ValueError("export_tables_from_perturb_layerwise 需要 mode=layerwise 的 summary.json")

    base = dict(summary.get("base") or {})
    base_mm = _extract_mmstar_metrics(base)
    base_bench = _extract_6bench_metrics(base)

    results = dict(summary.get("results") or {})
    need_types = ["act_noise", "path_noise"]
    for t in need_types:
        if t not in results:
            raise ValueError(f"layerwise 导表需要 results 里包含 {need_types}；当前缺少: {t}")

    layers = sorted({int(k) for k in dict(results["act_noise"]).keys() if str(k).isdigit()})
    if not layers:
        raise ValueError("未发现 layerwise layers（summary.results.act_noise.* 为空）")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 论文逐层表：1 位小数
    dec = 1
    mm_keys = ["Overall", "CP", "FGP", "IR", "LR", "MA", "S&T"]
    bench_cols = [
        ("chartqa", "CQA"),
        ("hallusionbench", "HB"),
        ("mmbench", "MMB"),
        ("ocr_vqa", "OCRVQA"),
        ("realworldqa", "RWQA"),
        ("scienceqa", "SQA"),
    ]

    # (type, layer) -> pct values（用于 bold/underline 计算）
    mm_pct: dict[str, dict[int, dict[str, float]]] = {t: {} for t in need_types}
    bench_pct: dict[str, dict[int, dict[str, float]]] = {t: {} for t in need_types}

    for t in need_types:
        for layer in layers:
            obj = dict(dict(results[t]).get(str(layer)) or {})
            runs = list(obj.get("runs") or [])
            mm_med = _median_of_runs(runs, _extract_mmstar_metrics, mm_keys)
            b_med = _median_of_runs(runs, _extract_6bench_metrics, [k for k, _ in bench_cols])
            mm_pct[t][layer] = {k: _pct(mm_med.get(k, 0.0), decimals=dec) for k in mm_keys}
            bench_pct[t][layer] = {k: _pct(b_med.get(k, 0.0), decimals=dec) for k, _ in bench_cols}

    # bold/underline：每个 type 组内，按列在所有 layers 上取 max/min
    mm_best: dict[str, dict[str, set[int]]] = {t: {} for t in need_types}
    mm_worst: dict[str, dict[str, set[int]]] = {t: {} for t in need_types}
    for t in need_types:
        for metric in mm_keys:
            vals = [float(mm_pct[t][layer].get(metric, 0.0)) for layer in layers]
            best_i, worst_i = _best_worst_indices(vals)
            mm_best[t][metric] = {layers[i] for i in best_i}
            mm_worst[t][metric] = {layers[i] for i in worst_i}

    bench_best: dict[str, dict[str, set[int]]] = {t: {} for t in need_types}
    bench_worst: dict[str, dict[str, set[int]]] = {t: {} for t in need_types}
    for t in need_types:
        for metric, _abbr in bench_cols:
            vals = [float(bench_pct[t][layer].get(metric, 0.0)) for layer in layers]
            best_i, worst_i = _best_worst_indices(vals)
            bench_best[t][metric] = {layers[i] for i in best_i}
            bench_worst[t][metric] = {layers[i] for i in worst_i}

    # --- MMStar layerwise table ---
    mm_lines = [
        "% Auto-generated by prepeft plot.tables (kind=perturb_layerwise)",
        "\\begin{table*}[htbp]",
        "\\setlength{\\tabcolsep}{0.6mm}",
        "\\setlength{\\belowcaptionskip}{2pt}",
        "\\renewcommand{\\arraystretch}{0.88}",
        "\\setlength{\\extrarowheight}{0.5pt}",
        "\\centering",
        "\\scriptsize",
        (
            "\\caption{Performance impact of model layers on MMStar after adding perturbations, "
            "where bold and underlined text indicate the highest and lowest values in each column.}"
        ),
        "\\label{tab:main:mmstar_layer_noise}",
        "\\resizebox{0.85\\textwidth}{!}{%",
        "\\begin{tabular}{ccccccccccccccc}",
        "\\toprule",
        (
            "\\multirow{2}{*}{\\textbf{L}} & \\multicolumn{7}{c}{\\rule{0pt}{1.55ex}ActNoise} & "
            "\\multicolumn{7}{c}{\\rule{0pt}{1.55ex}PathNoise} \\\\"
        ),
        "\\cmidrule(lr){2-8}\\cmidrule(lr){9-15}",
        (
            "\\rule{0pt}{1.55ex} & Overall & CP & FGP & IR & LR & MA & S\\&T & "
            "Overall & CP & FGP & IR & LR & MA & S\\&T \\\\"
        ),
        "\\midrule",
    ]
    for layer in layers:
        # L 列 + Act(7) + Path(7)
        act_cells: list[str] = []
        path_cells: list[str] = []
        for metric in mm_keys:
            v_act = float(mm_pct["act_noise"][layer].get(metric, 0.0))
            v_path = float(mm_pct["path_noise"][layer].get(metric, 0.0))
            b0 = _pct(base_mm.get(metric, 0.0), decimals=dec)

            c_act = _fmt_cell(v_act, b0, decimals=dec)
            c_path = _fmt_cell(v_path, b0, decimals=dec)
            if layer in mm_best["act_noise"][metric]:
                c_act = f"\\textbf{{{c_act}}}"
            if layer in mm_worst["act_noise"][metric]:
                c_act = f"\\underline{{{c_act}}}"
            if layer in mm_best["path_noise"][metric]:
                c_path = f"\\textbf{{{c_path}}}"
            if layer in mm_worst["path_noise"][metric]:
                c_path = f"\\underline{{{c_path}}}"
            act_cells.append(c_act)
            path_cells.append(c_path)

        mm_lines.append(
            f"\\multicolumn{{1}}{{c|}}{{{layer}}}&"
            f"\\multicolumn{{1}}{{c|}}{{{act_cells[0]}}} & "
            + " & ".join(act_cells[1:6])
            + f" & \\multicolumn{{1}}{{c|}}{{{act_cells[6]}}} &"
            f"\\multicolumn{{1}}{{c|}}{{{path_cells[0]}}} & "
            + " & ".join(path_cells[1:6])
            + " \\\\"
        )
    mm_lines += ["\\bottomrule", "\\end{tabular}", "}\\end{table*}", ""]
    (out_dir / "tab_main_mmstar_layer_noise.tex").write_text("\n".join(mm_lines), encoding="utf-8")

    # CSV（便于核对）
    mm_csv_rows: list[dict[str, Any]] = []
    for layer in layers:
        r = {"layer": layer}
        for t in need_types:
            for metric in mm_keys:
                r[f"{t}:{metric}"] = float(mm_pct[t][layer].get(metric, 0.0))
        mm_csv_rows.append(r)
    pd.DataFrame(mm_csv_rows).to_csv(out_dir / "tab_main_mmstar_layer_noise.csv", index=False)

    # --- 6bench layerwise table ---
    b_lines = [
        "% Auto-generated by prepeft plot.tables (kind=perturb_layerwise)",
        "\\begin{table*}[htbp]",
        "\\setlength{\\belowcaptionskip}{1pt}",
        "\\setlength{\\tabcolsep}{1mm}",
        "\\renewcommand{\\arraystretch}{0.65}",
        "\\setlength{\\extrarowheight}{0.4pt}",
        "\\centering",
        (
            "\\caption{Performance impact of model layers on specific benchmarks after adding "
            "perturbation, where bold and underlined text indicate the highest and lowest "
            "values in each column.}"
        ),
        "\\label{tab:main:bench_layer_noise}",
        "\\begin{tabular}{@{}ccccccccccccc@{}}",
        "\\toprule",
        (
            "\\multirow{2}{*}{\\textbf{Layer}} & "
            "\\multicolumn{6}{c}{\\rule{0pt}{1.55ex}ActNoise} & "
            "\\multicolumn{6}{c}{\\rule{0pt}{1.55ex}PathNoise} \\\\"
        ),
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}",
        (
            "\\rule{0pt}{1.55ex} & CQA & HB & MMB & OCRVQA & RWQA & \\multicolumn{1}{c|}{SQA} & "
            "CQA & HB & MMB & OCRVQA & RWQA & SQA \\\\ \\midrule"
        ),
    ]
    for layer in layers:
        act_cells: list[str] = []
        path_cells: list[str] = []
        for metric, _abbr in bench_cols:
            v_act = float(bench_pct["act_noise"][layer].get(metric, 0.0))
            v_path = float(bench_pct["path_noise"][layer].get(metric, 0.0))
            b0 = _pct(base_bench.get(metric, 0.0), decimals=dec)
            c_act = _fmt_cell(v_act, b0, decimals=dec)
            c_path = _fmt_cell(v_path, b0, decimals=dec)
            if layer in bench_best["act_noise"][metric]:
                c_act = f"\\textbf{{{c_act}}}"
            if layer in bench_worst["act_noise"][metric]:
                c_act = f"\\underline{{{c_act}}}"
            if layer in bench_best["path_noise"][metric]:
                c_path = f"\\textbf{{{c_path}}}"
            if layer in bench_worst["path_noise"][metric]:
                c_path = f"\\underline{{{c_path}}}"
            act_cells.append(c_act)
            path_cells.append(c_path)

        b_lines.append(
            f"\\multicolumn{{1}}{{c|}}{{{layer}}}&"
            + " & ".join(act_cells[:5])
            + f" & \\multicolumn{{1}}{{c|}}{{{act_cells[5]}}} &"
            + " & ".join(path_cells)
            + " \\\\"
        )
        # 论文在 0-7 与 8-15 间插入 midrule（视觉上分段）
        if layer == 7 or layer == 15:
            b_lines.append("\\midrule")

    b_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (out_dir / "tab_main_bench_layer_noise.tex").write_text("\n".join(b_lines), encoding="utf-8")

    bench_csv_rows: list[dict[str, Any]] = []
    for layer in layers:
        r = {"layer": layer}
        for t in need_types:
            for metric, _abbr in bench_cols:
                r[f"{t}:{metric}"] = float(bench_pct[t][layer].get(metric, 0.0))
        bench_csv_rows.append(r)
    pd.DataFrame(bench_csv_rows).to_csv(out_dir / "tab_main_bench_layer_noise.csv", index=False)


def export_tables_from_pathnoise_sweep(input_run_dirs: list[Path], out_dir: Path) -> None:
    """
    从多次 PathNoise segmented run_dir 汇总 sweep 表（附录）：
    - `tab_app_mmstar_pathnoise.tex`
    - `tab_app_pathnoise_benchmarks.tex`
    """
    if not input_run_dirs:
        raise ValueError("pathnoise_sweep 需要非空 input_run_dirs")

    items: list[tuple[float, Path, dict[str, Any]]] = []
    for rd in input_run_dirs:
        sp = Path(rd) / "summary.json"
        if not sp.exists():
            raise FileNotFoundError(f"未找到 summary.json：{sp}")
        s = _load_json(sp)
        strength = float(
            dict(s.get("type_strengths") or {}).get("path_noise", s.get("strength", 0.0))
        )
        items.append((strength, Path(rd), s))
    items.sort(key=lambda x: x[0])

    base = dict(items[0][2].get("base") or {})
    base_mm = _extract_mmstar_metrics(base)
    base_bench = _extract_6bench_metrics(base)

    segments_all: list[str] = []
    for _w, _rd, s in items:
        res = dict(s.get("results") or {}).get("path_noise") or {}
        segments_all.extend(list(dict(res).keys()))
    segments = sorted(set(segments_all), key=_segment_order_key)
    if not segments:
        raise ValueError("pathnoise_sweep 未发现 segments（summary.results.path_noise.* 为空）")

    dec = 1
    mm_keys = ["Overall", "CP", "FGP", "IR", "LR", "MA", "S&T"]
    bench_cols = [
        ("chartqa", "CQA"),
        ("hallusionbench", "HB"),
        ("mmbench", "MMB"),
        ("ocr_vqa", "OCRVQA"),
        ("realworldqa", "RWQA"),
        ("scienceqa", "SQA"),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)

    def med_mm_for(summary_obj: dict[str, Any], seg: str) -> dict[str, float]:
        obj = dict(
            dict(dict(summary_obj.get("results") or {}).get("path_noise") or {}).get(seg) or {}
        )
        runs = list(obj.get("runs") or [])
        med = _median_of_runs(runs, _extract_mmstar_metrics, mm_keys)
        return {k: _pct(med.get(k, 0.0), decimals=dec) for k in mm_keys}

    def med_bench_for(summary_obj: dict[str, Any], seg: str) -> dict[str, float]:
        obj = dict(
            dict(dict(summary_obj.get("results") or {}).get("path_noise") or {}).get(seg) or {}
        )
        runs = list(obj.get("runs") or [])
        med = _median_of_runs(runs, _extract_6bench_metrics, [k for k, _ in bench_cols])
        return {k: _pct(med.get(k, 0.0), decimals=dec) for k, _ in bench_cols}

    # --- MMStar sweep table ---
    mm_lines = [
        "% Auto-generated by prepeft plot.tables (kind=pathnoise_sweep)",
        "\\begin{table*}[htbp]",
        "\\centering",
        (
            "\\caption{PathNoise performance on MMStar, path-x-y denotes the rank of the "
            "$S$ matrix decomposed by SVD as x and the weight of the new path as y, where "
            "bold and underlined text indicate the highest and lowest values in each "
            "column, \\ensuremath{\\downarrow} indicates the performance decline compared "
            "to the original model.}"
        ),
        "\\label{tab:app:mmstar_pathnoise}",
        "\\begin{tabular}{@{}ccccccccc@{}}",
        "\\toprule",
        (
            "\\multirow{2}{*}{Layer} & "
            "\\multirow{2}{*}{Perturbation} & "
            "\\multirow{2}{*}{Overall} & "
            "\\multicolumn{6}{c}{MMStar} \\\\ "
            "\\cmidrule(l){4-9}"
        ),
        " &  &  & CP & FGP & IR & LR & MA & S\\&T \\\\ \\midrule",
    ]

    for seg_i, seg in enumerate(segments):
        s0, e0 = _segment_order_key(seg)
        seg_name = _segment_name_by_index(seg_i)

        rows: list[dict[str, Any]] = []
        for w, _rd, s in items:
            mm = med_mm_for(s, seg)
            rows.append({"w": float(w), **mm})

        best_by_col: dict[str, set[int]] = {}
        worst_by_col: dict[str, set[int]] = {}
        for k in mm_keys:
            vals = [float(r.get(k, 0.0)) for r in rows]
            bi, wi = _best_worst_indices(vals)
            best_by_col[k] = set(bi)
            worst_by_col[k] = set(wi)

        seg_label = (
            "\\multicolumn{1}{c|}{\\multirow{"
            f"{len(rows)}"
            "}{*}{\\begin{tabular}[c]{@{}c@{}}"
            f"{s0}-{e0}\\\\ ({seg_name})"
            "\\end{tabular}}}"
        )

        for i, r in enumerate(rows):
            w = float(r["w"])
            pert_name = f"path-32-{w:.1f}"
            cells = []
            for metric in mm_keys:
                v = float(r.get(metric, 0.0))
                b0 = _pct(base_mm.get(metric, 0.0), decimals=dec)
                cell = _fmt_cell(v, b0, decimals=dec)
                if i in best_by_col[metric]:
                    cell = f"\\textbf{{{cell}}}"
                if i in worst_by_col[metric]:
                    cell = f"\\underline{{{cell}}}"
                cells.append(cell)

            left = seg_label if i == 0 else "\\multicolumn{1}{c|}{}"
            mm_lines.append(
                f"{left} & \\multicolumn{{1}}{{c|}}{{{pert_name}}} & " + " & ".join(cells) + " \\\\"
            )
        if seg_i != len(segments) - 1:
            mm_lines.append("\\midrule")

    mm_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (out_dir / "tab_app_mmstar_pathnoise.tex").write_text("\n".join(mm_lines), encoding="utf-8")

    # --- 6bench sweep table ---
    b_lines = [
        "% Auto-generated by prepeft plot.tables (kind=pathnoise_sweep)",
        "\\begin{table*}[htbp]",
        "\\centering",
        (
            "\\caption{PathNoise performance on ChartQA (CQA), HallusionBench (HB), "
            "MMBench (MMB), OCRVQA, RealWorldQA (RWQA), and ScienceQA (SQA), "
            "path-x-y denotes the rank of the $S$ matrix decomposed by SVD as x and "
            "the weight of the new path as y, where bold and underlined text "
            "indicate the highest and lowest values in each column, "
            "\\ensuremath{\\downarrow} indicates the performance decline compared "
            "to the original model.}"
        ),
        "\\label{tab:app:pathnoise_benchmarks}",
        "\\setlength{\\belowcaptionskip}{0pt}",
        "\\begin{tabular}{@{}cccccccc@{}}",
        "\\toprule",
        "Layer & Perturbation & CQA & HB & MMB & OCRVQA & RWQA & SQA \\\\ \\midrule",
    ]

    for seg_i, seg in enumerate(segments):
        s0, e0 = _segment_order_key(seg)
        seg_name = _segment_name_by_index(seg_i)
        rows: list[dict[str, Any]] = []
        for w, _rd, s in items:
            b = med_bench_for(s, seg)
            rows.append({"w": float(w), **b})

        best_by_col: dict[str, set[int]] = {}
        worst_by_col: dict[str, set[int]] = {}
        for k, _abbr in bench_cols:
            vals = [float(r.get(k, 0.0)) for r in rows]
            bi, wi = _best_worst_indices(vals)
            best_by_col[k] = set(bi)
            worst_by_col[k] = set(wi)

        seg_label = (
            "\\multicolumn{1}{c|}{\\multirow{"
            f"{len(rows)}"
            "}{*}{\\begin{tabular}[c]{@{}c@{}}"
            f"{s0}-{e0}\\\\ ({seg_name})"
            "\\end{tabular}}}"
        )

        for i, r in enumerate(rows):
            w = float(r["w"])
            pert_name = f"path-32-{w:.1f}"
            cells = []
            for k, _abbr in bench_cols:
                v = float(r.get(k, 0.0))
                b0 = _pct(base_bench.get(k, 0.0), decimals=dec)
                cell = _fmt_cell(v, b0, decimals=dec)
                if i in best_by_col[k]:
                    cell = f"\\textbf{{{cell}}}"
                if i in worst_by_col[k]:
                    cell = f"\\underline{{{cell}}}"
                cells.append(cell)

            left = seg_label if i == 0 else "\\multicolumn{1}{c|}{}"
            b_lines.append(
                f"{left} & \\multicolumn{{1}}{{c|}}{{{pert_name}}} & " + " & ".join(cells) + " \\\\"
            )
        if seg_i != len(segments) - 1:
            b_lines.append("\\midrule")

    b_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (out_dir / "tab_app_pathnoise_benchmarks.tex").write_text("\n".join(b_lines), encoding="utf-8")


def _merge_perturb_layerwise_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if not summaries:
        raise ValueError("空 summaries，无法合并")

    base = dict(summaries[0])
    if str(base.get("mode", "")).strip().lower() != "layerwise":
        raise ValueError("仅支持合并 mode=layerwise 的扰动 summary")

    tol = 1e-6
    base_overall = float(base.get("base_overall", 0.0))
    base_benches = dict(base.get("base_benches") or {})

    merged_results: dict[str, dict[str, Any]] = {}
    for s in summaries:
        if str(s.get("mode", "")).strip().lower() != "layerwise":
            raise ValueError("发现非 layerwise summary，拒绝合并")
        if list(s.get("types") or []) != list(base.get("types") or []):
            raise ValueError("summary.types 不一致，拒绝合并")
        if dict(s.get("type_strengths") or {}) != dict(base.get("type_strengths") or {}):
            raise ValueError("summary.type_strengths 不一致，拒绝合并")

        # base_overall/base_benches 理论上应一致；允许很小的浮点噪声（避免合并被卡死）
        if abs(float(s.get("base_overall", 0.0)) - base_overall) > tol:
            raise ValueError("summary.base_overall 不一致，拒绝合并")
        s_benches = dict(s.get("base_benches") or {})
        if set(s_benches.keys()) != set(base_benches.keys()):
            raise ValueError("summary.base_benches 的 key 不一致，拒绝合并")
        for k, v in base_benches.items():
            if abs(float(s_benches.get(k, 0.0)) - float(v)) > tol:
                raise ValueError(f"summary.base_benches[{k}] 不一致，拒绝合并")

        for p, per_target in dict(s.get("results") or {}).items():
            mt = merged_results.setdefault(str(p), {})
            for target, obj in dict(per_target or {}).items():
                k = str(target)
                if k in mt:
                    raise ValueError(f"重复的 target={k}（type={p}），拒绝合并")
                mt[k] = obj

    merged = dict(base)
    merged["results"] = merged_results
    return merged


def run_export_tables(config_path: str, run_dir: Path) -> None:
    cfg = load_yaml_with_inherits(config_path)
    write_config_snapshot(run_dir, cfg)
    artifacts = ensure_artifacts(run_dir)

    p = dict(cfg.get("plot") or {})
    kind = str(p.get("kind", "peft_layerwise")).strip().lower()

    if kind in {"peft_layerwise", "perturb_segmented", "perturb_layerwise"}:
        if kind == "perturb_layerwise" and p.get("input_run_dirs"):
            input_dirs = [Path(str(d)).expanduser().resolve() for d in list(p["input_run_dirs"])]
            summaries: list[dict[str, Any]] = []
            for rd in input_dirs:
                sp = rd / "summary.json"
                if not sp.exists():
                    raise FileNotFoundError(f"未找到 summary.json：{sp}")
                summaries.append(_load_json(sp))
            summary = _merge_perturb_layerwise_summaries(summaries)
        else:
            input_run_dir = Path(str(p["input_run_dir"])).expanduser().resolve()
            summary_path = input_run_dir / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"未找到 summary.json：{summary_path}")
            summary = _load_json(summary_path)

        if kind == "peft_layerwise":
            export_tables_from_peft_layerwise(summary, out_dir=artifacts.tables_dir)
        elif kind == "perturb_segmented":
            export_tables_from_perturb_segmented(summary, out_dir=artifacts.tables_dir)
        else:
            export_tables_from_perturb_layerwise(summary, out_dir=artifacts.tables_dir)
        logger.info("表格导出完成：%s", artifacts.tables_dir)
        return

    if kind == "pathnoise_sweep":
        input_dirs = list(p.get("input_run_dirs") or [])
        if not input_dirs:
            raise ValueError("kind=pathnoise_sweep 需要 plot.input_run_dirs（run_dir 列表）")
        run_dirs = [Path(str(d)).expanduser().resolve() for d in input_dirs]
        export_tables_from_pathnoise_sweep(run_dirs, out_dir=artifacts.tables_dir)
        logger.info("表格导出完成：%s", artifacts.tables_dir)
        return

    raise ValueError(f"plot.tables 未知 kind：{kind}")
