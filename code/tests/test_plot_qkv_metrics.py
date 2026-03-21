from __future__ import annotations

import numpy as np
import pandas as pd

from prepeft.plot.qkv_metrics import plot_qkv_metrics


def test_plot_qkv_metrics_writes_pdf(tmp_path) -> None:
    layers = [0, 1, 2, 3]
    kinds = ["q", "k", "v"]
    rows_norm = []
    rows_raw = []
    for layer in layers:
        for kind in kinds:
            rows_norm.append(
                {
                    "layer": layer,
                    "kind": kind,
                    "name": f"toy.layer{layer}.qkv[{kind}]",
                    "variance": 0.1 * layer,
                    "l2": 0.2 * layer,
                    "cond": 0.3 * layer,
                }
            )
            rows_raw.append(
                {
                    "layer": layer,
                    "kind": kind,
                    "name": f"toy.layer{layer}.qkv[{kind}]",
                    "variance": float(layer + 1),
                    "l2": float((layer + 1) * 10),
                    "cond": np.inf if (layer == 2 and kind == "k") else float((layer + 1) * 100),
                }
            )

    df_norm = pd.DataFrame(rows_norm)
    df_raw = pd.DataFrame(rows_raw)

    out = tmp_path / "normalized_qkvweights_metrics_1.pdf"
    plot_qkv_metrics(
        df_norm=df_norm,
        df_raw=df_raw,
        metrics=["variance", "l2", "cond"],
        out_path=out,
        title="toy",
        topk=2,
        mark_layers=[1, 999],  # 999 不存在，应被忽略
    )
    assert out.exists()
    assert out.stat().st_size > 0
