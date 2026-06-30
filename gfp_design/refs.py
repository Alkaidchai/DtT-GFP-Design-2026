"""Parse reference sequences from the competition input file.

The file ``AAseqs_of_5_GFP_proteins_20260511.txt`` is a small text file
with five FASTA-style records (one per parent) and ``#`` comment lines
listing the recommended PDB ID. ``load_refs()`` returns the mapping of
parent name to sequence in memory; ``to_fasta()`` is a writer for
consumers that need an on-disk FASTA.

Validation:
    * Five parents expected: avGFP, amacGFP, cgreGFP, ppluGFP, sfGFP.
    * Sequence alphabet restricted to the 20 canonical amino acids.
    * Length must equal the expected length per parent (raises if not).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

# Canonical amino acid alphabet (20 letters, no ambiguity codes).
AA_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")

# Expected per-parent sequence length for the competition input.
EXPECTED_LENGTHS: Mapping[str, int] = {
    "avGFP": 238,
    "amacGFP": 238,
    "cgreGFP": 235,
    "ppluGFP": 222,
    "sfGFP": 238,
}

# Recommended PDB IDs (informational; ProteinMPNN actually loads PDBs
# from the configured ssm_dir / pdb_dir).
PDB_IDS: Mapping[str, str] = {
    "avGFP": "2WUR",
    "amacGFP": "7LG4",
    "cgreGFP": "2HPW",
    "ppluGFP": "2G6X",
    "sfGFP": "2B3P",
}


def load_refs(path: str | Path) -> dict[str, str]:
    """Return ``{parent_name: sequence}`` parsed from a FASTA-style txt file."""
    raw = Path(path).read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=>)", raw.strip())
    out: dict[str, str] = {}
    for block in blocks:
        match = re.match(r"^>(\S+)\s*\n(.+?)(?=\n#|\Z)", block, re.DOTALL)
        if not match:
            continue
        name = match.group(1).strip()
        seq = re.sub(r"[^A-Z]", "", match.group(2).upper())
        if not seq:
            continue
        bad = set(seq) - AA_ALPHABET
        if bad:
            raise ValueError(
                f"Non-canonical residues in {name}: {sorted(bad)}"
            )
        out[name] = seq

    missing = set(EXPECTED_LENGTHS) - set(out)
    if missing:
        raise ValueError(f"Missing reference sequences for: {sorted(missing)}")

    for parent, expected_len in EXPECTED_LENGTHS.items():
        if len(out[parent]) != expected_len:
            raise ValueError(
                f"{parent}: expected length {expected_len}, got {len(out[parent])}"
            )

    return out


def to_fasta(refs: Mapping[str, str], path: str | Path) -> Path:
    """Write a mapping of parent->sequence as a plain FASTA file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for name, seq in refs.items():
            fh.write(f">{name}\n{seq}\n")
    return out_path
