from __future__ import annotations

from pathlib import Path

import pytest

from prepeft.data.modelscope_utils import (
    ModelScopeDownloadSpec,
    ensure_modelscope_dataset_downloaded,
    parse_modelscope_download_spec,
)


def test_parse_modelscope_download_spec_defaults(tmp_path: Path) -> None:
    spec = parse_modelscope_download_spec({"ms_id": "swift/ScienceQA"}, default_root=tmp_path)
    assert spec is not None
    assert spec.ms_id == "swift/ScienceQA"
    assert Path(spec.local_dir).name == "swift__ScienceQA"
    assert spec.revision == "master"
    assert spec.confirm is False


def test_ensure_modelscope_dataset_downloaded_requires_confirm(tmp_path: Path) -> None:
    spec = ModelScopeDownloadSpec(
        ms_id="swift/ScienceQA",
        local_dir=str(tmp_path / "swift__ScienceQA"),
        confirm=False,
        allow_patterns=["README.md"],
    )
    with pytest.raises(RuntimeError) as e:
        ensure_modelscope_dataset_downloaded(spec)
    assert "未显式确认" in str(e.value)
