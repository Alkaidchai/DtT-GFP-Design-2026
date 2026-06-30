"""Tests for ``gfp_design.candidates``: numbering conventions, parsing,
new-Cys detection.
"""
from __future__ import annotations

import pytest

from gfp_design.candidates import (
    apply_mutations,
    candidate_id,
    count_new_cysteines,
    format_mutation_set,
    parse_mutation_set,
    shift_to_0_based,
    shift_to_1_based,
)


def test_parse_mutation_set_one_based_default():
    out = parse_mutation_set("R167H:A205T")
    assert out == [("R", 167, "H"), ("A", 205, "T")]


def test_parse_mutation_set_zero_based_shifts():
    """0-based input must come out as 1-based positions."""
    out = parse_mutation_set("R167H:A205T", numbering="0-based")
    assert out == [("R", 168, "H"), ("A", 206, "T")]


def test_parse_mutation_set_rejects_unknown_numbering():
    with pytest.raises(ValueError, match="numbering"):
        parse_mutation_set("R167H", numbering="weird")


def test_format_round_trip():
    muts = [("R", 168, "H"), ("A", 206, "T")]
    s = format_mutation_set(muts, numbering="1-based")
    assert s == "R168H:A206T"
    assert format_mutation_set(muts, numbering="0-based") == "R167H:A205T"


def test_shift_helpers_round_trip():
    original = "R167H:A205T"
    one_based = shift_to_1_based(original)
    assert one_based == "R168H:A206T"
    assert shift_to_0_based(one_based) == original


def test_apply_mutations_uses_1_based():
    parent = "ARSTNV"            # positions 1=A, 2=R, 3=S, 4=T, 5=N, 6=V
    mutated = apply_mutations(parent, [("S", 3, "X")])
    assert mutated == "ARXTNV"


def test_apply_mutations_rejects_wrong_from_aa():
    parent = "ARSTNV"
    with pytest.raises(ValueError, match="Parent mismatch"):
        apply_mutations(parent, [("Q", 3, "X")])


def test_count_new_cysteines_basic():
    parent = "ARSTNV"
    # V6C is a brand-new Cys.
    assert count_new_cysteines(parent, "V6C") == 1
    # No mutation is no new cysteine.
    assert count_new_cysteines(parent, "S3T") == 0


def test_count_new_cysteines_existing_c_does_not_count():
    parent = "ARCTNV"          # position 3 is already C
    # Hypothetical token "C3C" is a no-op; it must not count.
    assert count_new_cysteines(parent, "C3C") == 0


def test_count_new_cysteines_zero_based_input():
    parent = "ARSTNVC"          # position 7 is already C
    # Historical 0-based token "V5C" -> 1-based "V6C" -> new cys (parent pos 6 is V).
    assert count_new_cysteines(parent, "V5C", numbering="0-based") == 1


def test_candidate_id_is_deterministic():
    a = candidate_id("avGFP", "novel", "R168H:A206T")
    b = candidate_id("avGFP", "novel", "R168H:A206T")
    assert a == b
    assert a.startswith("avGFP_novel_")
    assert len(a.split("_")[-1]) == 10
