"""Strict-NaN aggregation tests for the ThermoMPNN backend."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gfp_design.backends.thermompnn import (
    ThermoMPNNConfig,
    aggregate_strict,
    lookup_ssm,
    score_table,
)


def test_aggregate_all_present():
    sum_, n_app, n_skip = aggregate_strict([-0.1, -0.2, 0.3])
    assert sum_ == pytest.approx(0.0, abs=1e-12)
    assert n_app == 3
    assert n_skip == 0


def test_aggregate_any_missing_is_nan():
    sum_, n_app, n_skip = aggregate_strict([-0.1, None, 0.3])
    assert np.isnan(sum_)
    assert n_app == 2
    assert n_skip == 1


def test_aggregate_all_missing():
    sum_, n_app, n_skip = aggregate_strict([None, None])
    assert np.isnan(sum_)
    assert n_app == 0
    assert n_skip == 2


def test_lookup_returns_none_when_missing(fake_ssm_table):
    # Position 14 is intentionally absent.
    assert lookup_ssm(fake_ssm_table, 14, "I", "L") is None


def test_score_table_strict_propagates_nan(synthetic_candidates, fake_ssm_table):
    # P_A SSM = fake table. P_B SSM = empty table (all candidates will
    # miss). Strict policy: P_B candidates must have NaN.
    parent_ssm = {
        "P_A": fake_ssm_table,
        "P_B": fake_ssm_table.iloc[0:0],  # empty
    }
    cfg = ThermoMPNNConfig(ssm_dir="<unused>", nan_policy="strict")
    out = score_table(synthetic_candidates, parent_ssm, cfg)
    pa = out[out["parent"] == "P_A"]
    pb = out[out["parent"] == "P_B"]

    # c08 mutates position 14 (V14L) which is absent from the SSM
    # table -> n_skipped == 1 -> ddg_sum NaN.
    c08 = pa[pa["candidate_id"] == "c08"].iloc[0]
    assert c08["thermo_n_skipped"] >= 1
    assert np.isnan(c08["thermo_ddg_sum"])

    # All P_B candidates must have skipped > 0 and NaN sum.
    assert (pb["thermo_n_skipped"] > 0).all()
    assert pb["thermo_ddg_sum"].isna().all()


def test_rejects_nonstrict_policy(synthetic_candidates, fake_ssm_table):
    with pytest.raises(ValueError):
        score_table(
            synthetic_candidates,
            {"P_A": fake_ssm_table, "P_B": fake_ssm_table.iloc[0:0]},
            ThermoMPNNConfig(ssm_dir="<unused>", nan_policy="lenient"),
        )
