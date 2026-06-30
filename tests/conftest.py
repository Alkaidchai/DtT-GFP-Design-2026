"""Shared synthetic fixtures for the public test suite.

No fixture in this module reads from a private filesystem location,
from the competition data files, or from the historical parquets.  All
inputs are constructed in memory from constants defined here.

Mutation tokens follow ``[from_aa][1-based-pos][to_aa]`` and ALL of
them are consistent with the parent sequence they reference: parsing
+ applying the mutation would succeed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# Two short fake "GFP" sequences.  Any mutation referenced below must be
# consistent with the parent's residue at that position.
#
# FAKE_PARENT_A positions of interest (1-based):
#   1=M  2=S  3=K  4=G  5=E  6=E  7=L  8=F  9=T  10=G  11=V  12=V
#   13=P 14=I 15=L 16=V 17=E 18=L 19=D 20=G 21=D 22=V 23=N 24=G
#   25=H 26=K 27=F 28=S 29=V 30=S
#
# FAKE_PARENT_B positions of interest (1-based):
#   1=M  2=P  3=A  4=M  5=K  6=I  7=E  8=C  9=R
FAKE_PARENT_A = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVT"   # 62 aa
FAKE_PARENT_B = "MPAMKIECRITGTLNGVEFELVGGGEGTPEQGRMTNKMKSTKGALTFSPYLLSHVMGYGFYHFGTYPS"   # 67 aa


@pytest.fixture
def parent_seqs() -> dict[str, str]:
    return {"P_A": FAKE_PARENT_A, "P_B": FAKE_PARENT_B}


@pytest.fixture
def synthetic_candidates() -> pd.DataFrame:
    """A 10-row candidate table with the columns the ranking pipeline needs.

    All mutation tokens here agree with the FAKE_PARENT_* sequences.
    Position 14 (P_A: ``I``) is referenced by c08 and c09 so the
    strict-NaN ThermoMPNN test can probe a deliberately-missing SSM
    row.  ``V11C`` (c05) and ``V12C`` (c09) introduce new cysteines.
    """
    rows = [
        # candidate_id, parent, mutation_set, n_muts, sequence,
        # source_pool, primary_lane, lane_confidence, calibrated_LCB, thermo_ddg_sum
        ("c01", "P_A", "V29T",             1, FAKE_PARENT_A, "novel",  "L1.avGFP",   "full", 3.85, -0.50),
        ("c02", "P_A", "K3R",              1, FAKE_PARENT_A, "novel",  "L1.avGFP",   "full", 3.50, -0.10),
        ("c03", "P_A", "K3R:V29T",         2, FAKE_PARENT_A, "novel",  "L1.avGFP",   "full", 3.78,  0.20),  # thermo > 0
        ("c04", "P_A", "E5I",              1, FAKE_PARENT_A, "novel",  "L1.avGFP",   "low",  3.90, -0.30),  # low conf
        ("c05", "P_A", "V11C",             1, FAKE_PARENT_A, "novel",  "L1.avGFP",   "full", 3.95, -0.40),  # new-Cys
        ("c06", "P_B", "M4A",              1, FAKE_PARENT_B, "anchor", "L2.amacGFP", "full", 3.82, -0.55),  # anchor
        ("c07", "P_B", "M4A:K5R",          2, FAKE_PARENT_B, "novel",  "L2.amacGFP", "full", 3.80, -0.45),  # wrong pool
        ("c08", "P_A", "V29A:I14L:K3R:L7E",4, FAKE_PARENT_A, "novel",  "L3.avGFP",   "full", 3.30, -0.80),
        ("c09", "P_A", "V29A:V12C:K3R:L7E",4, FAKE_PARENT_A, "novel",  "L3.avGFP",   "full", 3.30, -0.90),  # new-Cys
        ("c10", "P_B", "M1V",              1, FAKE_PARENT_B, "novel",  "L1.sfGFP",   "full", 4.50, -0.20),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "candidate_id", "parent", "mutation_set", "n_muts", "sequence",
            "source_pool", "primary_lane", "lane_confidence",
            "calibrated_LCB", "thermo_ddg_sum",
        ],
    )
    df["esmc_sum"] = [0.9, 0.4, 0.6, 0.7, 1.1, 1.2, 0.8, 1.0, 0.5, 1.3]
    df["mpnn_delta_nll"] = [-0.05, 0.10, -0.02, -0.01, -0.08, -0.06, -0.03, -0.04, -0.07, -0.09]
    df["new_cys_introduced"] = [0, 0, 0, 0, 1, 0, 0, 0, 1, 0]
    df["in_exclusion_list"] = [False] * len(df)
    return df


@pytest.fixture
def fake_ssm_table() -> pd.DataFrame:
    """A small SSM-style table for FAKE_PARENT_A.

    Covers positions 1..20 EXCEPT position 14, which is intentionally
    omitted so that any candidate carrying a ``*14*`` substitution
    triggers a strict-NaN aggregation in test_thermo_nan.py.
    """
    rows = []
    rng = np.random.default_rng(0)
    for pos in range(1, 21):
        if pos == 14:
            continue
        wt = FAKE_PARENT_A[pos - 1]
        for to in "ACDEFGHIKLMNPQRSTVWY":
            rows.append(
                {
                    "position": pos,
                    "from_aa": wt,
                    "to_aa": to,
                    "ddg_pred": float(rng.normal(0, 1)),
                }
            )
    return pd.DataFrame(rows)
