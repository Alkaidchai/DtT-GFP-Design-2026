"""Reciprocal Rank Fusion (RRF) over ESMC, ProteinMPNN, ThermoMPNN.

Ranking conventions:
    * tool ranks computed per parent (one parquet = one parent),
    * direction: ``rank_esmc`` higher-better, ``rank_mpnn`` and
      ``rank_thermo`` lower-better,
    * NaN scores skipped (their tool rank stays NaN; component = 0),
    * ``k = 60`` Reciprocal Rank Fusion constant,
    * ``rrf_total`` = sum of the three components,
    * ``rrf_rank_in_lane`` computed per (parent, primary_lane) descending,
      method="min".
"""
from __future__ import annotations

import pandas as pd

RRF_K_DEFAULT = 60


def compute_tool_ranks(
    df: pd.DataFrame,
    *,
    parent_col: str = "parent",
    esmc_col: str = "esmc_sum",
    mpnn_col: str = "mpnn_delta_nll",
    thermo_col: str = "thermo_ddg_sum",
) -> pd.DataFrame:
    """Add ``rank_esmc``, ``rank_mpnn``, ``rank_thermo`` columns (per parent)."""
    out = df.copy()
    out["rank_esmc"] = out.groupby(parent_col)[esmc_col].rank(
        ascending=False, method="min"
    )
    out["rank_mpnn"] = out.groupby(parent_col)[mpnn_col].rank(
        ascending=True, method="min"
    )
    out["rank_thermo"] = out.groupby(parent_col)[thermo_col].rank(
        ascending=True, method="min"
    )
    return out


def compute_rrf(df: pd.DataFrame, *, k: int = RRF_K_DEFAULT) -> pd.DataFrame:
    """Add ``rrf_esmc``, ``rrf_mpnn``, ``rrf_thermo``, ``rrf_total`` columns.

    NaN tool rank -> component value is 0 (matches the historical
    pipeline behaviour).
    """
    out = df.copy()
    for tool in ("esmc", "mpnn", "thermo"):
        rank_col = f"rank_{tool}"
        out[f"rrf_{tool}"] = (1.0 / (k + out[rank_col])).fillna(0.0)
    out["rrf_total"] = out["rrf_esmc"] + out["rrf_mpnn"] + out["rrf_thermo"]
    return out


def compute_lane_rank(
    df: pd.DataFrame,
    *,
    parent_col: str = "parent",
    lane_col: str = "primary_lane",
    rrf_total_col: str = "rrf_total",
    none_value: str = "NONE",
) -> pd.DataFrame:
    """Add ``rrf_rank_in_lane`` and ``rrf_rank_overall`` columns.

    Lane rank is per (parent, primary_lane) DESCENDING on ``rrf_total``
    (higher RRF = lane rank 1). Rows with ``primary_lane == "NONE"``
    get NaN lane rank. The overall rank is per-parent (also descending).
    """
    out = df.copy()
    eligible = out[out[lane_col] != none_value]
    out["rrf_rank_in_lane"] = (
        eligible.groupby([parent_col, lane_col])[rrf_total_col]
        .rank(ascending=False, method="min")
    )
    out["rrf_rank_overall"] = (
        out.groupby(parent_col)[rrf_total_col].rank(ascending=False, method="min")
    )
    return out


def full_rrf_pipeline(
    df: pd.DataFrame,
    *,
    k: int = RRF_K_DEFAULT,
    parent_col: str = "parent",
    esmc_col: str = "esmc_sum",
    mpnn_col: str = "mpnn_delta_nll",
    thermo_col: str = "thermo_ddg_sum",
    lane_col: str = "primary_lane",
    none_value: str = "NONE",
) -> pd.DataFrame:
    """Run tool ranks -> RRF components -> lane rank -> overall rank."""
    step1 = compute_tool_ranks(
        df,
        parent_col=parent_col,
        esmc_col=esmc_col,
        mpnn_col=mpnn_col,
        thermo_col=thermo_col,
    )
    step2 = compute_rrf(step1, k=k)
    step3 = compute_lane_rank(
        step2,
        parent_col=parent_col,
        lane_col=lane_col,
        none_value=none_value,
    )
    return step3
