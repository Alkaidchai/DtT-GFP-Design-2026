"""Assign candidates to the portfolio categories used for ranking.

The category labels are an internal diversity policy, not competition rules.
Candidates that satisfy no category receive ``primary_lane='NONE'``.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _in_mutation_range(series: pd.Series, meta: Mapping) -> pd.Series:
    if "n_muts" in meta:
        lo, hi = meta["n_muts"]
        return series.between(int(lo), int(hi))
    if "n_muts_max" in meta:
        return series.between(1, int(meta["n_muts_max"]))
    return pd.Series(True, index=series.index)


def assign_primary_lanes(df: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """Apply parent, mutation-count, LCB, and sfGFP cross-filter rules."""
    out = df.copy()
    out["primary_lane"] = "NONE"
    out["lane_confidence"] = "none"

    scored = out[["esmc_sum", "mpnn_delta_nll", "thermo_ddg_sum"]].notna().sum(axis=1)
    out.loc[scored >= 3, "lane_confidence"] = "full"
    out.loc[scored == 2, "lane_confidence"] = "low"

    lanes = cfg.get("lanes", {})
    # Order is binding: the tighter L1 safety category takes precedence over
    # the overlapping avGFP L3 gamble at n_muts=4.
    for lane in ("L1.avGFP", "L1.sfGFP", "L2.amacGFP", "L2.ppluGFP"):
        meta = lanes.get(lane, {})
        if not meta:
            continue
        mask = (
            out["parent"].eq(meta["parent"])
            & _in_mutation_range(out["n_muts"], meta)
            & out["primary_lane"].eq("NONE")
        )
        if "lcb_floor" in meta:
            mask &= out["calibrated_LCB"].ge(float(meta["lcb_floor"]))
        if lane == "L1.sfGFP":
            cross = cfg.get("sfgfp_cross_filter_v1", {})
            mask &= out["esmc_sum"].ge(float(cross["esmc_sum_min"]))
            mask &= out["mpnn_delta_nll"].le(float(cross["mpnn_delta_nll_max"]))
            mask &= out["thermo_ddg_sum"].le(float(cross["thermo_ddg_sum_max"]))
        out.loc[mask, "primary_lane"] = lane

    meta = lanes.get("L3.avGFP", {})
    if meta:
        base = (
            out["parent"].eq(meta["parent"])
            & _in_mutation_range(out["n_muts"], meta)
            & out["calibrated_LCB"].ge(float(meta["lcb_floor"]))
            & out["primary_lane"].eq("NONE")
            & out["thermo_ddg_sum"].notna()
        )
        eligible = out.loc[base, "thermo_ddg_sum"]
        if not eligible.empty:
            pct = float(meta.get("thermo_top_pct", 10)) / 100.0
            threshold = float(eligible.quantile(pct, interpolation="higher"))
            out.loc[base & out["thermo_ddg_sum"].le(threshold), "primary_lane"] = "L3.avGFP"

    return out
