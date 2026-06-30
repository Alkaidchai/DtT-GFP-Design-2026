import json

import pytest

from gfp_design.backends.proteinmpnn import _write_variant_jsonl


def test_variant_jsonl_replaces_name_and_single_chain_sequence(tmp_path):
    base = {"name": "parent", "seq": "AAAA", "seq_chain_A": "AAAA", "coords_chain_A": {}}
    out = tmp_path / "variants.jsonl"
    mapping = _write_variant_jsonl(base, {"WT": "AAAA", "mut": "AKAA"}, out)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert mapping == {"variant_000000": "WT", "variant_000001": "mut"}
    assert rows[1]["seq"] == "AKAA"
    assert rows[1]["seq_chain_A"] == "AKAA"


def test_variant_jsonl_rejects_length_mismatch(tmp_path):
    base = {"name": "parent", "seq": "AAAA", "seq_chain_A": "AAAA"}
    with pytest.raises(ValueError):
        _write_variant_jsonl(
            base, {"WT": "AAAA", "bad": "AAA"}, tmp_path / "bad.jsonl"
        )


def test_variant_jsonl_projects_full_sequence_onto_resolved_backbone(tmp_path):
    base = {"name": "parent", "seq": "CDE", "seq_chain_A": "CDE"}
    out = tmp_path / "variants.jsonl"
    _write_variant_jsonl(base, {"WT": "ABCDE", "mut": "ABKDE"}, out)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows[0]["seq_chain_A"] == "CDE"
    assert rows[1]["seq_chain_A"] == "KDE"


def test_variant_jsonl_projects_candidate_to_each_chain(tmp_path):
    base = {
        "name": "parent",
        "seq": "CDEDE",
        "seq_chain_A": "CDE",
        "seq_chain_B": "DE",
    }
    out = tmp_path / "multichain.jsonl"
    _write_variant_jsonl(base, {"WT": "ABCDE", "mut": "ABKDE"}, out)
    mutant = json.loads(out.read_text().splitlines()[1])
    assert mutant["seq_chain_A"] == "KDE"
    assert mutant["seq_chain_B"] == "DE"
    assert mutant["seq"] == "KDEDE"
