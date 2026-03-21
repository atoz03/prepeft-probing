from __future__ import annotations

import pytest


def test_qwen25_vl_guard_raises_on_old_transformers() -> None:
    # 本仓库默认 transformers==4.37.2（InternVL2 历史兼容口径），
    # Qwen2.5-VL 需要更高版本；这里确保报错信息清晰可操作。
    from prepeft.eval.qwen25_vl import _require_transformers

    with pytest.raises(RuntimeError) as e:
        _require_transformers(min_version="999.0.0")
    assert "transformers" in str(e.value).lower()
