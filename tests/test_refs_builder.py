"""Tests for ``gfp_design.refs`` (reference sequence parser/validator)."""
from __future__ import annotations

from pathlib import Path

import pytest

from gfp_design import refs as _refs


VALID_BLOCK = """\
>avGFP
{avgfp}

# PDB 2WUR
>amacGFP
{amacgfp}

# PDB 7LG4
>cgreGFP
{cgregfp}

# PDB 2HPW
>ppluGFP
{ppluGFP}

# PDB 2G6X
>sfGFP
{sfgfp}

# PDB 2B3P
"""


def _seq(letter: str, length: int) -> str:
    return letter * length


def _build_valid_text() -> str:
    return VALID_BLOCK.format(
        avgfp=_seq("A", 238),
        amacgfp=_seq("D", 238),
        cgregfp=_seq("E", 235),
        ppluGFP=_seq("F", 222),
        sfgfp=_seq("G", 238),
    )


def test_load_refs_returns_all_five(tmp_path):
    fp = tmp_path / "refs.txt"
    fp.write_text(_build_valid_text())
    out = _refs.load_refs(fp)
    assert set(out.keys()) == {"avGFP", "amacGFP", "cgreGFP", "ppluGFP", "sfGFP"}
    assert len(out["avGFP"]) == 238
    assert len(out["amacGFP"]) == 238
    assert len(out["cgreGFP"]) == 235
    assert len(out["ppluGFP"]) == 222
    assert len(out["sfGFP"]) == 238


def test_load_refs_rejects_wrong_length(tmp_path):
    text = VALID_BLOCK.format(
        avgfp=_seq("A", 200),                # WRONG: should be 238
        amacgfp=_seq("D", 238),
        cgregfp=_seq("E", 235),
        ppluGFP=_seq("F", 222),
        sfgfp=_seq("G", 238),
    )
    fp = tmp_path / "refs_bad_length.txt"
    fp.write_text(text)
    with pytest.raises(ValueError, match=r"avGFP.*expected length 238"):
        _refs.load_refs(fp)


def test_load_refs_rejects_non_canonical(tmp_path):
    bad = "A" * 237 + "X"
    text = VALID_BLOCK.format(
        avgfp=bad,
        amacgfp=_seq("D", 238),
        cgregfp=_seq("E", 235),
        ppluGFP=_seq("F", 222),
        sfgfp=_seq("G", 238),
    )
    fp = tmp_path / "refs_bad_alphabet.txt"
    fp.write_text(text)
    with pytest.raises(ValueError, match=r"Non-canonical residues in avGFP"):
        _refs.load_refs(fp)


def test_load_refs_rejects_missing_parent(tmp_path):
    text = """\
>avGFP
{}

>amacGFP
{}
""".format(_seq("A", 238), _seq("D", 238))
    fp = tmp_path / "refs_missing.txt"
    fp.write_text(text)
    with pytest.raises(ValueError, match=r"Missing reference sequences for"):
        _refs.load_refs(fp)


def test_to_fasta_round_trip(tmp_path):
    fp = tmp_path / "refs.txt"
    fp.write_text(_build_valid_text())
    refs = _refs.load_refs(fp)
    fa_path = _refs.to_fasta(refs, tmp_path / "refs.fa")
    assert fa_path.exists()
    text = fa_path.read_text()
    for name in refs:
        assert f">{name}\n" in text
