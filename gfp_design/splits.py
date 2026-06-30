"""Exclusion-list / held-out splits.

``load_exclusion_list`` returns a ``set[str]`` of full sequences that
must not appear in the final submission. ``mark_exclusions`` annotates
a candidate DataFrame with ``in_exclusion_list``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def load_exclusion_list(path: str | Path) -> set[str]:
    """Return the set of full sequences listed in the exclusion CSV.

    Accepts any CSV with a ``Sequence`` column.
    """
    df = pd.read_csv(path)
    if "Sequence" not in df.columns:
        candidates = [c for c in df.columns if c.lower() == "sequence"]
        if not candidates:
            raise ValueError(
                f"Exclusion CSV must contain a 'Sequence' column. Got: {list(df.columns)}"
            )
        col = candidates[0]
    else:
        col = "Sequence"
    return set(df[col].dropna().astype(str).str.strip().tolist())


def mark_exclusions(df: pd.DataFrame, sequences: Iterable[str]) -> pd.DataFrame:
    """Return ``df`` with a new boolean ``in_exclusion_list`` column."""
    excl = set(sequences)
    out = df.copy()
    out["in_exclusion_list"] = out["sequence"].astype(str).isin(excl)
    return out
