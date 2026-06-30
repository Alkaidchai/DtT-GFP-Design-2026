"""ThermoMPNN single-site mutation (SSM) lookup with STRICT NaN policy.

For each candidate we look up the predicted ddG of every single-site
mutation in its mutation set. If ANY single lookup is missing in the
parent's SSM table, the candidate's ``thermo_ddg_sum`` is set to NaN
and ``thermo_n_skipped`` is incremented for each missing lookup.

This is the same rule used in the original day-4 pipeline: verified on
all five rrf parquets, ``thermo_ddg_sum`` is NaN iff
``thermo_n_skipped > 0`` with 100% agreement.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .. import candidates as _candidates


@dataclass
class ThermoMPNNConfig:
    ssm_dir: str
    nan_policy: str = "strict"     # "strict" -> any miss => NaN sum
    chain_id: str = "A"
    mutation_numbering: str = "1-based"
    thermompnn_home: str | None = None
    model_path: str | None = None
    python_executable: str = sys.executable


def generate_ssm(
    pdb_path: str | Path,
    output_dir: str | Path,
    cfg: ThermoMPNNConfig,
) -> Path:  # pragma: no cover - external tool
    """Run upstream ThermoMPNN single-site inference and return its CSV path."""
    home_raw = cfg.thermompnn_home or os.environ.get("THERMOMPNN_HOME")
    if not home_raw:
        raise RuntimeError(
            "ThermoMPNN location is required. Set models.thermompnn.home "
            "or export THERMOMPNN_HOME."
        )
    home = Path(os.path.expandvars(home_raw)).expanduser().resolve()
    script = home / "analysis" / "custom_inference.py"
    if not script.exists():
        raise FileNotFoundError(f"ThermoMPNN inference script not found: {script}")
    if not cfg.model_path:
        raise RuntimeError("ThermoMPNN model_path is required to generate an SSM table.")
    pdb_path = Path(pdb_path).expanduser().resolve()
    model_path = Path(os.path.expandvars(cfg.model_path)).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            cfg.python_executable,
            str(script),
            "--pdb", str(pdb_path),
            "--chain", cfg.chain_id,
            "--model_path", str(model_path),
            "--out_dir", str(out),
        ],
        cwd=home,
        check=True,
    )
    matches = sorted(out.glob("ThermoMPNN_inference_*.csv"))
    if not matches:
        raise RuntimeError(f"ThermoMPNN produced no inference CSV in {out}")
    return matches[-1]


def load_ssm_table(path: str | Path) -> pd.DataFrame:
    """Return an SSM table with the columns ``(position, from_aa, to_aa, ddg_pred)``.

    Accepts either parquet or CSV (auto-detected by suffix).
    """
    p = Path(path)
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    # Accept both the public normalized schema and upstream ThermoMPNN names.
    df = df.rename(
        columns={"wildtype": "from_aa", "mutation": "to_aa", "ddG_pred": "ddg_pred"}
    )
    required = {"position", "from_aa", "to_aa", "ddg_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"SSM table {p} missing columns: {sorted(missing)} (have {list(df.columns)})"
        )
    return df


def lookup_ssm(
    ssm: pd.DataFrame, position: int, from_aa: str, to_aa: str
) -> float | None:
    """Return the predicted ddG for one mutation, or ``None`` if missing."""
    mask = (
        (ssm["position"] == position)
        & (ssm["from_aa"] == from_aa)
        & (ssm["to_aa"] == to_aa)
    )
    row = ssm[mask]
    if len(row) == 0:
        return None
    return float(row["ddg_pred"].iloc[0])


def aggregate_strict(ddg_values: list[float | None]) -> tuple[float, int, int]:
    """Strict-NaN aggregation.

    Returns ``(thermo_ddg_sum, n_applied, n_skipped)``.

    Per the audit: if any lookup is missing (n_skipped > 0), the sum is
    NaN. Otherwise the sum is the ordinary numeric sum.
    """
    n_skipped = sum(1 for v in ddg_values if v is None)
    n_applied = len(ddg_values) - n_skipped
    if n_skipped > 0:
        return float("nan"), n_applied, n_skipped
    return float(sum(ddg_values)), n_applied, 0


def score_table(
    df: pd.DataFrame, parent_ssm: Mapping[str, pd.DataFrame], cfg: ThermoMPNNConfig
) -> pd.DataFrame:
    """Annotate ``df`` with ``thermo_ddg_sum``, ``thermo_n_applied``, ``thermo_n_skipped``."""
    if cfg.nan_policy != "strict":
        raise ValueError(
            f"Unsupported nan_policy: {cfg.nan_policy!r}. Only 'strict' is valid."
        )

    sums: list[float] = []
    applied: list[int] = []
    skipped: list[int] = []

    for parent, mut_str in zip(df["parent"], df["mutation_set"]):
        muts = _candidates.parse_mutation_set(
            mut_str, numbering=cfg.mutation_numbering
        )
        ssm = parent_ssm[parent]
        per_mut: list[float | None] = []
        for from_aa, pos, to_aa in muts:
            per_mut.append(lookup_ssm(ssm, pos, from_aa, to_aa))
        ddg_sum, n_ok, n_bad = aggregate_strict(per_mut)
        sums.append(ddg_sum)
        applied.append(n_ok)
        skipped.append(n_bad)

    out = df.copy()
    out["thermo_ddg_sum"] = np.asarray(sums, dtype=float)
    out["thermo_n_applied"] = np.asarray(applied, dtype=int)
    out["thermo_n_skipped"] = np.asarray(skipped, dtype=int)
    return out
