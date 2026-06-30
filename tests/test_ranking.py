"""Synthetic-data tests for the ranking module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gfp_design.ranking import (
    compute_lane_rank,
    compute_rrf,
    compute_tool_ranks,
    full_rrf_pipeline,
    RRF_K_DEFAULT,
)


def test_rrf_k_default():
    assert RRF_K_DEFAULT == 60


def test_rank_directions(synthetic_candidates):
    df = compute_tool_ranks(synthetic_candidates)
    # ESMC is higher-is-better. The candidate with esmc_sum = 1.3 (c10)
    # must have ESMC rank 1 within its parent ("P_B"). Among P_B rows
    # c10 has 1.3 (highest) and c06 has 1.2.
    pb = df[df["parent"] == "P_B"].set_index("candidate_id")
    assert pb.loc["c10", "rank_esmc"] == 1.0
    assert pb.loc["c06", "rank_esmc"] == 2.0

    # MPNN is lower-is-better. P_A's lowest mpnn_delta_nll is c05 at -0.08.
    pa = df[df["parent"] == "P_A"].set_index("candidate_id")
    assert pa["mpnn_delta_nll"].idxmin() == "c05"
    assert pa.loc["c05", "rank_mpnn"] == 1.0

    # Thermo is lower-is-better. P_A's lowest thermo is c09 at -0.90.
    assert pa["thermo_ddg_sum"].idxmin() == "c09"
    assert pa.loc["c09", "rank_thermo"] == 1.0


def test_rrf_formula(synthetic_candidates):
    df = compute_tool_ranks(synthetic_candidates)
    out = compute_rrf(df, k=60)
    # For each tool, rrf_<tool> must equal 1/(60+rank_<tool>)
    for tool in ("esmc", "mpnn", "thermo"):
        comp = out[f"rrf_{tool}"]
        rank = out[f"rank_{tool}"]
        expected = 1.0 / (60 + rank)
        assert np.allclose(comp.fillna(0), expected.fillna(0))
    # rrf_total = sum of components
    assert np.allclose(
        out["rrf_total"],
        out["rrf_esmc"] + out["rrf_mpnn"] + out["rrf_thermo"],
    )


def test_nan_rank_component_zero():
    """A NaN tool score must give rank NaN and rrf component 0."""
    df = pd.DataFrame(
        {
            "parent": ["X", "X"],
            "esmc_sum": [0.5, np.nan],
            "mpnn_delta_nll": [-0.1, -0.2],
            "thermo_ddg_sum": [0.0, 0.1],
        }
    )
    out = compute_rrf(compute_tool_ranks(df), k=60)
    # Second row has esmc NaN -> rank_esmc NaN -> rrf_esmc 0
    assert np.isnan(out.iloc[1]["rank_esmc"])
    assert out.iloc[1]["rrf_esmc"] == 0.0


def test_lane_rank_grouped_per_parent_and_lane(synthetic_candidates):
    df = full_rrf_pipeline(synthetic_candidates, k=60)
    # Within (P_A, L1.avGFP) there are 5 candidates: c01..c05. Their lane
    # ranks must be a permutation of {1, 2, 3, 4, 5}.
    sub = df[(df["parent"] == "P_A") & (df["primary_lane"] == "L1.avGFP")]
    assert sorted(sub["rrf_rank_in_lane"].tolist()) == [1.0, 2.0, 3.0, 4.0, 5.0]
    # Within (P_B, L2.amacGFP) there are 2 candidates: c06, c07.
    sub = df[(df["parent"] == "P_B") & (df["primary_lane"] == "L2.amacGFP")]
    assert sorted(sub["rrf_rank_in_lane"].tolist()) == [1.0, 2.0]


def test_none_lane_is_nan(synthetic_candidates):
    df = synthetic_candidates.copy()
    df.loc[df["candidate_id"] == "c10", "primary_lane"] = "NONE"
    out = full_rrf_pipeline(df)
    nan_rows = out[out["primary_lane"] == "NONE"]
    assert nan_rows["rrf_rank_in_lane"].isna().all()
