"""Validation utilities: file integrity, schema, funnel counts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import pandas as pd


FROZEN_SUBMISSION_SHA256 = (
    "92bc63355bce5b9286c8bcba907e8ef639bddbfa480699b0988a20fc5627b221"
)
FROZEN_SUBMISSION_BYTES = 1480


RRF_PARQUET_SCHEMA: list[str] = [
    "candidate_id", "parent", "mutation_set", "mutation_set_0based", "n_muts",
    "sequence", "pred_mean", "calibrated_LCB", "esmc_sum", "mpnn_score",
    "mpnn_delta_nll", "thermo_ddg_sum", "thermo_n_applied", "thermo_n_skipped",
    "has_esmc", "has_mpnn", "has_thermo", "n_tools", "parent_check",
    "rank_esmc", "rank_mpnn", "rank_thermo", "rrf_esmc", "rrf_mpnn",
    "rrf_thermo", "rrf_total", "lane_confidence", "eligible_L1_avGFP",
    "eligible_L1_sfGFP", "eligible_L2_amacGFP", "eligible_L2_ppluGFP",
    "eligible_L3_avGFP", "sfgfp_cross_filter_passes", "primary_lane",
    "rrf_rank_in_lane", "rrf_rank_overall",
]


def sha256_of_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen_submission(path: str | Path) -> dict:
    """Verify ``results/submission_official.csv`` against the recorded SHA256."""
    p = Path(path)
    size = p.stat().st_size
    digest = sha256_of_file(p)
    return {
        "path": str(p),
        "size_bytes": size,
        "sha256": digest,
        "size_match": size == FROZEN_SUBMISSION_BYTES,
        "sha256_match": digest == FROZEN_SUBMISSION_SHA256,
    }


def check_parquet_schema(
    path: str | Path, expected: list[str] | None = None
) -> dict:
    """Confirm a parquet file has the expected columns (order-insensitive)."""
    df = pd.read_parquet(path)
    expected = expected or RRF_PARQUET_SCHEMA
    have = set(df.columns)
    want = set(expected)
    return {
        "path": str(path),
        "have_columns": sorted(have),
        "missing": sorted(want - have),
        "extra": sorted(have - want),
        "match": have == want,
    }


def compute_funnel_counts(
    parquets: Mapping[str, str | Path],
) -> dict[str, dict[str, int]]:
    """Tally row counts per stage parquet.

    ``parquets`` maps stage name -> path; the returned dict maps
    stage name -> {parent: row_count, total: row_count}.
    """
    counts: dict[str, dict[str, int]] = {}
    for stage, path in parquets.items():
        df = pd.read_parquet(path)
        parent_counts = df["parent"].value_counts().to_dict()
        parent_counts["total"] = len(df)
        counts[stage] = parent_counts
    return counts


def write_stage_summary(
    *,
    out_path: str | Path,
    reference_descriptive: dict | None = None,
    current_run: dict,
    rrf_meta: dict,
    metadata: dict,
    reference: dict | None = None,
) -> Path:
    """Write the public ``stage_validation_summary.json`` deliverable.

    The two top-level blocks are ``reference_descriptive`` (historical
    day-4 counts; descriptive only) and ``current_run`` (this
    invocation). Numerical drift between them is expected — see the
    "Limitation: historical ESMC scores" note in ``README.md`` — and is
    not a failure condition.

    The legacy ``reference=`` keyword is accepted as a backward-compat
    alias for ``reference_descriptive=`` and emits the new key in the
    JSON output. New code should pass ``reference_descriptive=``.
    """
    if reference_descriptive is None and reference is None:
        raise TypeError(
            "write_stage_summary() requires reference_descriptive= "
            "(or the legacy reference= alias)."
        )
    block = reference_descriptive if reference_descriptive is not None else reference
    payload = {
        "schema_version": "1",
        "reference_descriptive": block,
        "current_run": current_run,
        "rrf": rrf_meta,
        "frozen_submission": {
            "sha256": FROZEN_SUBMISSION_SHA256,
            "size_bytes": FROZEN_SUBMISSION_BYTES,
            "schema": ["Team_Name", "Seq_ID", "Sequence"],
            "n_rows": 6,
            "team_name": "DtT",
        },
        "thermompnn_nan_policy": "strict",
        "metadata": metadata,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2))
    return p
