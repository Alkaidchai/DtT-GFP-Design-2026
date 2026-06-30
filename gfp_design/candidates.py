"""Stage A: candidate identifiers, anchor/novel pool tagging, mutation
parsing utilities.

This module is intentionally lightweight — combinatorial enumeration
strategies are exposed as composable functions rather than as a fixed
pipeline. The repository ships the parts needed to reproduce the
ranking + portfolio selection given an existing candidate parquet.

## Mutation numbering conventions

Two conventions coexist in the historical artifacts:

* **1-based** (the scientific convention used everywhere else in this
  repo): the first residue of the protein is position 1.
* **0-based** (the convention used in the generated candidate
  parquets' ``mutation_set`` column): the first residue is position 0,
  but tokens still look like ``R167H``. We empirically verified that
  every token is checked against the reference WT residue at that offset.

To work with these candidate parquets, call
``parse_mutation_set(text, numbering="0-based")`` (or use
``shift_to_1_based`` first). Outputs from this package are ALWAYS in
1-based form; downstream tools (ProteinMPNN, ThermoMPNN, ESMC scoring)
all consume 1-based mutation labels.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable

import pandas as pd


_MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])([0-9]+)([ACDEFGHIKLMNPQRSTVWY])$")


def parse_mutation_set(
    text: str, *, numbering: str = "1-based"
) -> list[tuple[str, int, str]]:
    """Parse a mutation set string.

    Parameters
    ----------
    text : str
        Colon-separated mutation tokens, e.g. ``"R167H:A205T"``.
    numbering : {"1-based", "0-based"}, default "1-based"
        Convention used by the *input* string.  Output positions are
        ALWAYS returned 1-based; passing ``"0-based"`` shifts each
        position by +1 before returning.

    Returns
    -------
    list of (from_aa, 1-based pos, to_aa)
        Empty / None returns ``[]``.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    if numbering not in ("1-based", "0-based"):
        raise ValueError(
            f"numbering must be '1-based' or '0-based', got {numbering!r}"
        )
    shift = 1 if numbering == "0-based" else 0
    items = [item.strip() for item in str(text).split(":") if item.strip()]
    out: list[tuple[str, int, str]] = []
    for tok in items:
        match = _MUT_RE.match(tok)
        if not match:
            raise ValueError(f"Cannot parse mutation token: {tok!r}")
        out.append((match.group(1), int(match.group(2)) + shift, match.group(3)))
    return out


def format_mutation_set(
    muts: Iterable[tuple[str, int, str]],
    *,
    numbering: str = "1-based",
) -> str:
    """Render a (from_aa, 1-based pos, to_aa) iterable to a colon string.

    Pass ``numbering="0-based"`` to subtract one from each position
    when writing back to the historical convention.
    """
    if numbering not in ("1-based", "0-based"):
        raise ValueError(
            f"numbering must be '1-based' or '0-based', got {numbering!r}"
        )
    shift = -1 if numbering == "0-based" else 0
    return ":".join(f"{f}{p + shift}{t}" for (f, p, t) in muts)


def shift_to_1_based(text: str) -> str:
    """Convert a 0-based mutation string (historical convention) to 1-based.

    Round-trip-safe: ``shift_to_0_based(shift_to_1_based(text)) == text``
    for any parseable input.
    """
    muts = parse_mutation_set(text, numbering="0-based")
    return format_mutation_set(muts, numbering="1-based")


def shift_to_0_based(text: str) -> str:
    """Convert a 1-based mutation string to the historical 0-based convention."""
    muts = parse_mutation_set(text, numbering="1-based")
    return format_mutation_set(muts, numbering="0-based")


def apply_mutations(
    parent_sequence: str, muts: Iterable[tuple[str, int, str]]
) -> str:
    """Apply a list of ``(from_aa, 1-based_pos, to_aa)`` substitutions."""
    chars = list(parent_sequence)
    for from_aa, pos, to_aa in muts:
        idx = pos - 1
        if not 0 <= idx < len(chars):
            raise IndexError(
                f"Mutation position {pos} outside sequence length {len(chars)}"
            )
        if chars[idx] != from_aa:
            raise ValueError(
                f"Parent mismatch at position {pos}: "
                f"expected {from_aa}, found {chars[idx]}"
            )
        chars[idx] = to_aa
    return "".join(chars)


def candidate_id(parent: str, source_pool: str, mutation_set: str) -> str:
    """Stable short ID: ``<parent>_<source_pool>_<10-hex>``.

    The ten-hex suffix is a truncated SHA-256 of
    ``"{parent}|{mutation_set}"``. ``mutation_set`` is hashed as-is, so
    callers must pass a CANONICALISED string (e.g. all-1-based, sorted
    by position) for the IDs to be stable across runs.
    """
    digest = hashlib.sha256(
        f"{parent}|{mutation_set}".encode("utf-8")
    ).hexdigest()
    return f"{parent}_{source_pool}_{digest[:10]}"


def count_new_cysteines(
    parent_sequence: str, mutation_set: str, *, numbering: str = "1-based"
) -> int:
    """Count substitutions of the form X->C where parent_WT is not C.

    ``numbering`` selects the convention used in ``mutation_set``.
    """
    muts = parse_mutation_set(mutation_set, numbering=numbering)
    new = 0
    for from_aa, pos, to_aa in muts:
        if to_aa == "C" and from_aa != "C":
            # Re-check the parent WT at the 1-based position to guard
            # against the historical 0-based-labelled-as-1-based bug.
            if parent_sequence[pos - 1] != "C":
                new += 1
    return new


def annotate_new_cys(
    df: pd.DataFrame,
    parent_seqs: dict[str, str],
    *,
    numbering: str = "1-based",
) -> pd.DataFrame:
    """Add ``new_cys_introduced`` (int) and ``has_new_cys`` (bool) columns."""
    out = df.copy()
    new_cys: list[int] = []
    for parent, mut in zip(out["parent"], out["mutation_set"]):
        seq = parent_seqs[parent]
        new_cys.append(count_new_cysteines(seq, mut, numbering=numbering))
    out["new_cys_introduced"] = new_cys
    out["has_new_cys"] = [bool(n) for n in new_cys]
    return out
