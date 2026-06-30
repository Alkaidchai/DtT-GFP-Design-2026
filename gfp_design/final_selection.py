"""Portfolio selection policy.

The historical run produced a six-candidate portfolio under an explicit
set of human-curation rules in addition to the algorithmic per-lane top
ranking. This module turns that policy into configurable code:

    Composition lock:
        2 x L1.avGFP + 1 x L1.sfGFP + 1 x L2.amacGFP + 1 x L2.ppluGFP + 1 x L3.avGFP

    Per-slot source pool:
        L1.avGFP_1, L1.avGFP_2, L1.sfGFP, L2.ppluGFP, L3.avGFP -> novel
        L2.amacGFP -> anchor

    Hard rules (applied to every candidate):
        - no_new_cysteine
        - exclusion-list filter
        - F167V family cap (count <= 1 across the final six)
        - require_lane_confidence_full

    L1 secondary slot (L1.avGFP_2):
        thermo_ddg_sum <= 0 AND lcb_margin >= l1_secondary_lcb_margin_min

    L3 hybrid rule:
        pre-filter thermo_ddg_sum < 0; walk down rrf_total DESCENDING.

The walk per slot is deterministic. If no candidate satisfies all rules,
the slot remains empty and ``select_portfolio`` returns ``status="mismatch"``
with a per-slot diagnostic; the caller decides whether that is an error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import pandas as pd


@dataclass
class SelectionPolicy:
    composition: Mapping[str, int] = field(default_factory=lambda: {
        "L1.avGFP": 2,
        "L1.sfGFP": 1,
        "L2.amacGFP": 1,
        "L2.ppluGFP": 1,
        "L3.avGFP": 1,
    })
    lane_source_pool: Mapping[str, str] = field(default_factory=lambda: {
        "L1.avGFP_1": "novel",
        "L1.avGFP_2": "novel",
        "L1.sfGFP": "novel",
        "L2.amacGFP": "anchor",
        "L2.ppluGFP": "novel",
        "L3.avGFP": "novel",
    })
    no_new_cysteine: bool = True
    f167v_max: int = 1
    l1_secondary_lcb_margin_min: float = 0.30
    l1_secondary_thermo_max: float = 0.0
    l3_hybrid_thermo_filter: bool = True
    require_lane_confidence_full: bool = True
    lane_floors: Mapping[str, float] = field(default_factory=lambda: {
        "L1.avGFP": 3.3992,
        "L2.amacGFP": 3.5507,
        "L2.ppluGFP": 3.8058,
        "L3.avGFP": 3.1963,
    })


def _has_f167v(mutation_set: str | None) -> bool:
    if not mutation_set or pd.isna(mutation_set):
        return False
    return any(tok.strip().upper().startswith("F167") and tok.strip().upper().endswith("V")
               for tok in str(mutation_set).split(":"))


def _select_for_slot(
    pool: pd.DataFrame,
    *,
    slot: str,
    policy: SelectionPolicy,
    f167v_used: int,
    chosen_ids: set[str],
) -> tuple[pd.Series | None, str]:
    """Walk a per-slot candidate pool in policy order.

    Returns ``(row, reason)``. ``row`` is None when no candidate qualifies.
    """
    lane = "L1.avGFP" if slot.startswith("L1.avGFP") else slot

    # Sort:
    if lane == "L3.avGFP" and policy.l3_hybrid_thermo_filter:
        pool = pool[pool["thermo_ddg_sum"] < 0].sort_values(
            "rrf_total", ascending=False
        )
    else:
        pool = pool.sort_values("rrf_rank_in_lane", ascending=True)

    if pool.empty:
        return None, "empty_pool"

    floor = policy.lane_floors.get(lane)

    for _, row in pool.iterrows():
        cid = row["candidate_id"]
        if cid in chosen_ids:
            continue
        if policy.no_new_cysteine and row.get("new_cys_introduced", 0) > 0:
            continue
        if row.get("in_exclusion_list", False):
            continue
        if policy.require_lane_confidence_full and row.get("lane_confidence") != "full":
            continue
        if _has_f167v(row.get("mutation_set")) and f167v_used >= policy.f167v_max:
            continue
        if slot == "L1.avGFP_2":
            if row.get("thermo_ddg_sum") is None or pd.isna(row["thermo_ddg_sum"]):
                continue
            if row["thermo_ddg_sum"] > policy.l1_secondary_thermo_max:
                continue
            if floor is not None:
                margin = row["calibrated_LCB"] - floor
                if margin < policy.l1_secondary_lcb_margin_min:
                    continue
        return row, "selected"

    return None, "no_qualifier"


def select_portfolio(
    stage_e: pd.DataFrame, policy: SelectionPolicy | None = None
) -> dict:
    """Run the selection policy on a Stage E dataframe.

    Required columns in ``stage_e``:
        candidate_id, parent, source_pool, mutation_set, sequence,
        primary_lane, rrf_total, rrf_rank_in_lane, thermo_ddg_sum,
        calibrated_LCB, lane_confidence, new_cys_introduced,
        in_exclusion_list

    Returns ``dict(slots: [...], summary: {...})``. The portfolio is
    returned as a list of selection rows (or ``None`` per slot if no
    candidate qualified).
    """
    if policy is None:
        policy = SelectionPolicy()

    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    f167v_used = 0
    slot_order = [
        "L1.avGFP_1", "L1.avGFP_2", "L1.sfGFP",
        "L2.amacGFP", "L2.ppluGFP", "L3.avGFP",
    ]

    for slot in slot_order:
        lane = "L1.avGFP" if slot.startswith("L1.avGFP") else slot
        wanted_source = policy.lane_source_pool[slot]
        sub = stage_e[
            (stage_e["primary_lane"] == lane)
            & (stage_e["source_pool"] == wanted_source)
        ].copy()
        row, reason = _select_for_slot(
            sub,
            slot=slot,
            policy=policy,
            f167v_used=f167v_used,
            chosen_ids=chosen_ids,
        )
        if row is None:
            chosen.append({"slot": slot, "status": "empty", "reason": reason})
            continue
        chosen_ids.add(row["candidate_id"])
        if _has_f167v(row.get("mutation_set")):
            f167v_used += 1
        chosen.append(
            {
                "slot": slot,
                "status": "selected",
                "candidate_id": row["candidate_id"],
                "parent": row["parent"],
                "mutation_set": row["mutation_set"],
                "sequence": row["sequence"],
                "calibrated_LCB": float(row["calibrated_LCB"]),
                "thermo_ddg_sum": float(row["thermo_ddg_sum"]),
                "rrf_total": float(row["rrf_total"]),
                "rrf_rank_in_lane": float(row["rrf_rank_in_lane"]),
                "source_pool": row["source_pool"],
                "lane_confidence": row.get("lane_confidence", ""),
            }
        )

    status = "match" if all(s["status"] == "selected" for s in chosen) else "incomplete"
    return {
        "status": status,
        "slots": chosen,
        "policy": {
            "no_new_cysteine": policy.no_new_cysteine,
            "f167v_max": policy.f167v_max,
            "l1_secondary_lcb_margin_min": policy.l1_secondary_lcb_margin_min,
            "l1_secondary_thermo_max": policy.l1_secondary_thermo_max,
            "l3_hybrid_thermo_filter": policy.l3_hybrid_thermo_filter,
            "require_lane_confidence_full": policy.require_lane_confidence_full,
            "lane_source_pool": dict(policy.lane_source_pool),
            "composition": dict(policy.composition),
        },
    }


def to_submission_csv(
    selection: dict,
    *,
    team_name: str = "DtT",
) -> pd.DataFrame:
    """Render a selection result as a submission DataFrame.

    The resulting DataFrame uses the competition schema
    ``Team_Name, Seq_ID, Sequence``.
    """
    rows = []
    for i, slot in enumerate(
        s for s in selection["slots"] if s["status"] == "selected"
    ):
        rows.append(
            {"Team_Name": team_name, "Seq_ID": i + 1, "Sequence": slot["sequence"]}
        )
    return pd.DataFrame(rows, columns=["Team_Name", "Seq_ID", "Sequence"])


def diff_against_frozen(
    selection: dict, frozen: pd.DataFrame, *, team_name: str = "DtT"
) -> dict:
    """Return a structured diff between the policy output and the frozen submission."""
    proposed = to_submission_csv(selection, team_name=team_name)
    proposed_seqs = proposed["Sequence"].tolist()
    frozen_seqs = frozen["Sequence"].tolist()
    matches = [a == b for a, b in zip(proposed_seqs, frozen_seqs)]
    return {
        "n_proposed": len(proposed_seqs),
        "n_frozen": len(frozen_seqs),
        "n_match": int(sum(matches)),
        "per_slot": [
            {"seq_id": i + 1, "match": bool(m)} for i, m in enumerate(matches)
        ],
    }
