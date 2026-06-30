"""Tests for ``gfp_design.validation``."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from gfp_design import validation as _validation

PARQUET_ENGINE_AVAILABLE = any(
    importlib.util.find_spec(name) is not None for name in ("pyarrow", "fastparquet")
)
requires_parquet = pytest.mark.skipif(
    not PARQUET_ENGINE_AVAILABLE,
    reason="parquet engine is installed by the project dependency set",
)


def test_sha256_of_file_known_value(tmp_path):
    data = b"the quick brown fox jumps over the lazy dog"
    fp = tmp_path / "x.txt"
    fp.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert _validation.sha256_of_file(fp) == expected


def test_check_frozen_submission_matches(tmp_path):
    """A 1480-byte file with the recorded SHA256 must pass."""
    repo_results = (
        Path(__file__).resolve().parents[1] / "results" / "submission_official.csv"
    )
    # The packaged submission must satisfy the binding invariants.
    if repo_results.exists():
        info = _validation.check_frozen_submission(repo_results)
        assert info["size_match"] is True
        assert info["sha256_match"] is True


def test_check_frozen_submission_size_mismatch(tmp_path):
    fp = tmp_path / "fake.csv"
    fp.write_bytes(b"too small")
    info = _validation.check_frozen_submission(fp)
    assert info["size_match"] is False
    assert info["sha256_match"] is False


@requires_parquet
def test_check_parquet_schema_match(tmp_path):
    df = pd.DataFrame(
        {col: [0] for col in ["a", "b", "c"]}
    )
    fp = tmp_path / "tiny.parquet"
    df.to_parquet(fp)
    info = _validation.check_parquet_schema(fp, expected=["a", "b", "c"])
    assert info["match"] is True
    assert info["missing"] == []
    assert info["extra"] == []


@requires_parquet
def test_check_parquet_schema_missing_columns(tmp_path):
    df = pd.DataFrame({"a": [0], "b": [0]})  # missing "c"
    fp = tmp_path / "tiny.parquet"
    df.to_parquet(fp)
    info = _validation.check_parquet_schema(fp, expected=["a", "b", "c"])
    assert info["match"] is False
    assert "c" in info["missing"]
    assert info["extra"] == []


@requires_parquet
def test_compute_funnel_counts(tmp_path):
    df = pd.DataFrame(
        {"parent": ["X", "X", "Y", "Z"], "candidate_id": ["a", "b", "c", "d"]}
    )
    fp = tmp_path / "stage.parquet"
    df.to_parquet(fp)
    counts = _validation.compute_funnel_counts({"stage_x": fp})
    assert counts["stage_x"]["total"] == 4
    assert counts["stage_x"]["X"] == 2
    assert counts["stage_x"]["Y"] == 1
    assert counts["stage_x"]["Z"] == 1


def test_write_stage_summary(tmp_path):
    out_path = tmp_path / "stage_validation_summary.json"
    _validation.write_stage_summary(
        out_path=out_path,
        reference_descriptive={"source": "historical_day4_run"},
        current_run={"source": "public_pipeline_run", "status": "not_yet_executed"},
        rrf_meta={"k": 60},
        metadata={
            "historical_score_bit_reproducible": False,
            "historical_platform_snapshot_available": False,
            "public_reference_implementation": True,
        },
    )
    payload = json.loads(out_path.read_text())
    # reference_descriptive and current_run must be distinct top-level blocks.
    assert "reference_descriptive" in payload
    assert "current_run" in payload
    assert payload["reference_descriptive"]["source"] == "historical_day4_run"
    assert payload["current_run"]["status"] == "not_yet_executed"
    # Frozen submission invariants must be present.
    assert (
        payload["frozen_submission"]["sha256"]
        == _validation.FROZEN_SUBMISSION_SHA256
    )
    assert (
        payload["frozen_submission"]["size_bytes"]
        == _validation.FROZEN_SUBMISSION_BYTES
    )
    # Scope-correction flags must be carried through verbatim.
    assert payload["metadata"]["historical_score_bit_reproducible"] is False
    assert payload["metadata"]["public_reference_implementation"] is True


def test_write_stage_summary_legacy_reference_alias(tmp_path):
    """The legacy ``reference=`` keyword is still accepted but emits ``reference_descriptive``."""
    out_path = tmp_path / "stage_validation_summary.json"
    _validation.write_stage_summary(
        out_path=out_path,
        reference={"source": "historical_day4_run"},  # legacy keyword
        current_run={"source": "public_pipeline_run"},
        rrf_meta={"k": 60},
        metadata={},
    )
    payload = json.loads(out_path.read_text())
    assert "reference_descriptive" in payload
    assert "reference" not in payload  # never emit the old key
    assert payload["reference_descriptive"]["source"] == "historical_day4_run"
