"""Brightness regression and calibrated LCB.

The calibrated lower confidence bound (LCB) is computed as:

    calibrated_LCB = pred_mean + lcb_q25_used

where ``lcb_q25_used`` is the SIGNED 25th-percentile of the residual

    residual = true_log10_brightness - pred_mean

computed per ``(parent, n_muts_bin)`` group on the training set.
Bins follow the historical run: {1, 2, 3, 4_5, 6_8}.

This module exposes:
    * ``bin_n_muts(n)``           -> bin label
    * ``compute_q25_table(df, ...)`` -> ``{(parent, bin): float}``
    * ``calibrated_lcb(pred_mean, parent, n_muts, q25_table)`` -> float

Note: it does NOT train the per-parent regression itself; that lives
upstream (additive + epistatic + gradient-boosted models, combined into
``pred_mean``). The training routines are intentionally pluggable so the
public repo can run with any honest regression backend.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


N_MUTS_BIN_EDGES = [
    ("1", 1, 1),
    ("2", 2, 2),
    ("3", 3, 3),
    ("4_5", 4, 5),
    ("6_8", 6, 8),
]


def bin_n_muts(n_muts: int) -> str:
    """Return the historical-style bin label for ``n_muts``.

    Values outside 1..8 are clamped to the nearest bin.
    """
    for label, lo, hi in N_MUTS_BIN_EDGES:
        if lo <= n_muts <= hi:
            return label
    return "6_8" if n_muts > 8 else "1"


def compute_q25_table(
    train: pd.DataFrame,
    *,
    pred_col: str = "pred_mean",
    true_col: str = "true_log10_brightness",
    parent_col: str = "parent",
    n_muts_col: str = "n_muts",
) -> dict[tuple[str, str], float]:
    """Compute the signed q25 of residuals per (parent, n_muts_bin)."""
    df = train.copy()
    df["residual"] = df[true_col] - df[pred_col]
    df["_bin"] = df[n_muts_col].astype(int).apply(bin_n_muts)

    out: dict[tuple[str, str], float] = {}
    for (parent, bin_name), grp in df.groupby([parent_col, "_bin"]):
        out[(parent, bin_name)] = float(grp["residual"].quantile(0.25))
    return out


def calibrated_lcb(
    pred_mean: float | np.ndarray,
    parent: str,
    n_muts: int,
    q25_table: Mapping[tuple[str, str], float],
) -> float | np.ndarray:
    """Return ``pred_mean + q25(parent, bin_n_muts(n_muts))``.

    If the (parent, bin) is missing from the table the q25 is treated as
    0.0 (no calibration), and a warning would be a sensible addition in
    a noisy production environment.
    """
    bin_name = bin_n_muts(int(n_muts))
    q25 = q25_table.get((parent, bin_name), 0.0)
    return pred_mean + q25


def annotate_lcb(
    df: pd.DataFrame,
    q25_table: Mapping[tuple[str, str], float],
    *,
    parent_col: str = "parent",
    n_muts_col: str = "n_muts",
    pred_col: str = "pred_mean",
) -> pd.DataFrame:
    """Annotate ``df`` with ``lcb_bin_name``, ``lcb_q25_used``, and ``calibrated_LCB``."""
    out = df.copy()
    bins = out[n_muts_col].astype(int).apply(bin_n_muts)
    q25 = [q25_table.get((p, b), 0.0) for p, b in zip(out[parent_col], bins)]
    out["lcb_bin_name"] = bins
    out["lcb_q25_used"] = q25
    out["calibrated_LCB"] = out[pred_col] + np.asarray(q25, dtype=float)
    return out
