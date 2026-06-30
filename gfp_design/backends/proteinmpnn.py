"""Local ProteinMPNN score-only adapter.

The adapter calls the upstream ``parse_multiple_chains.py`` and
``protein_mpnn_run.py`` programs with argument arrays.  Candidate sequences are
inserted into duplicated parsed-backbone JSONL records and scored in one batch.
The published metric is ``NLL(mutant) - NLL(parent WT)``; lower is better.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from ..pdb_mapping import align_structure_to_reference


@dataclass
class ProteinMPNNConfig:
    backbone_dir: str
    proteinmpnn_home: str | None = None
    python_executable: str = sys.executable
    num_seq_per_target: int = 1
    batch_size: int = 1
    seed: int = 42


def _tool_home(cfg: ProteinMPNNConfig) -> Path:
    raw = cfg.proteinmpnn_home or os.environ.get("PROTEINMPNN_HOME")
    if not raw:
        raise RuntimeError(
            "ProteinMPNN location is required. Set models.proteinmpnn.home, "
            "pass proteinmpnn_home, or export PROTEINMPNN_HOME."
        )
    home = Path(os.path.expandvars(raw)).expanduser().resolve()
    required = [
        home / "protein_mpnn_run.py",
        home / "helper_scripts" / "parse_multiple_chains.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"ProteinMPNN files not found: {missing}")
    return home


def _write_variant_jsonl(
    parsed_record: dict, sequences: Mapping[str, str], path: Path
) -> dict[str, str]:
    """Write one parsed-backbone record per sequence.

    Returns a safe-name to original-name mapping.  Each resolved chain is
    independently aligned to the full parent sequence.  This supports both
    monomeric structures and the multichain ppluGFP backbone.
    """
    chain_keys = sorted(k for k in parsed_record if k.startswith("seq_chain_"))
    if not chain_keys:
        raise ValueError("Parsed ProteinMPNN record contains no seq_chain_* fields.")
    if not sequences:
        raise ValueError("At least one sequence (the parent WT) is required.")
    reference_sequence = next(iter(sequences.values()))
    chain_maps = {
        key: (
            str(parsed_record[key]),
            align_structure_to_reference(str(parsed_record[key]), reference_sequence),
        )
        for key in chain_keys
    }
    name_map: dict[str, str] = {}
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for i, (name, sequence) in enumerate(sequences.items()):
            if len(sequence) != len(reference_sequence):
                raise ValueError(
                    f"{name}: sequence length {len(sequence)} does not match "
                    f"parent reference length {len(reference_sequence)}."
                )
            safe = f"variant_{i:06d}"
            record = copy.deepcopy(parsed_record)
            record["name"] = safe
            resolved_chains: list[str] = []
            for chain_key in chain_keys:
                structure_sequence, structure_to_reference = chain_maps[chain_key]
                resolved = list(structure_sequence)
                for structure_idx, reference_idx in structure_to_reference.items():
                    resolved[structure_idx] = sequence[reference_idx]
                resolved_sequence = "".join(resolved)
                record[chain_key] = resolved_sequence
                resolved_chains.append(resolved_sequence)
            record["seq"] = "".join(resolved_chains)
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            name_map[safe] = name
    return name_map


def _load_npz_scores(score_dir: Path, name_map: Mapping[str, str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for path in score_dir.glob("*.npz"):
        stem = path.stem
        safe = next((n for n in name_map if stem == n or stem.startswith(n + "_")), None)
        if safe is None:
            continue
        data = np.load(path)
        value = np.asarray(data["score"]).reshape(-1)[0]
        scores[name_map[safe]] = float(value)
    missing = sorted(set(name_map.values()) - set(scores))
    if missing:
        preview = missing[:5]
        raise RuntimeError(
            f"ProteinMPNN produced no score for {len(missing)} sequences; "
            f"first missing names: {preview}"
        )
    return scores


def _run_proteinmpnn(
    pdb_path: Path, sequences: Mapping[str, str], cfg: ProteinMPNNConfig
) -> dict[str, float]:  # pragma: no cover - external tool
    home = _tool_home(cfg)
    with tempfile.TemporaryDirectory(prefix="gfp_mpnn_") as tmp_raw:
        tmp = Path(tmp_raw)
        pdb_dir = tmp / "pdb"
        pdb_dir.mkdir()
        local_pdb = pdb_dir / pdb_path.name
        local_pdb.write_bytes(pdb_path.read_bytes())

        parsed = tmp / "parsed.jsonl"
        subprocess.run(
            [
                cfg.python_executable,
                str(home / "helper_scripts" / "parse_multiple_chains.py"),
                "--input_path", str(pdb_dir),
                "--output_path", str(parsed),
            ],
            check=True,
        )
        records = [json.loads(line) for line in parsed.read_text(encoding="utf-8").splitlines() if line]
        if len(records) != 1:
            raise RuntimeError(f"Expected one parsed PDB record, found {len(records)}")

        variants = tmp / "variants.jsonl"
        name_map = _write_variant_jsonl(records[0], sequences, variants)
        out_dir = tmp / "out"
        subprocess.run(
            [
                cfg.python_executable,
                str(home / "protein_mpnn_run.py"),
                "--jsonl_path", str(variants),
                "--out_folder", str(out_dir),
                "--score_only", "1",
                "--save_score", "1",
                "--num_seq_per_target", str(cfg.num_seq_per_target),
                "--batch_size", str(cfg.batch_size),
                "--seed", str(cfg.seed),
            ],
            check=True,
        )
        return _load_npz_scores(out_dir / "score_only", name_map)


def compute_mpnn_delta(
    df: pd.DataFrame,
    parent_seqs: Mapping[str, str],
    cfg: ProteinMPNNConfig,
    *,
    runner=_run_proteinmpnn,
) -> pd.DataFrame:
    """Add ``mpnn_delta_nll = NLL(mutant) - NLL(parent WT)``."""
    out = df.copy()
    values = pd.Series(index=out.index, dtype="float64")
    backbone_dir = Path(cfg.backbone_dir)

    for parent, index in out.groupby("parent").groups.items():
        pdb_path = backbone_dir / f"{parent}.pdb"
        if not pdb_path.exists():
            raise FileNotFoundError(f"PDB not found for {parent}: {pdb_path}")
        sequences = {f"{parent}_WT": parent_seqs[parent]}
        for row_idx in index:
            sequences[str(out.at[row_idx, "candidate_id"])] = str(out.at[row_idx, "sequence"])
        scores = runner(pdb_path, sequences, cfg)
        wt_score = scores[f"{parent}_WT"]
        for row_idx in index:
            cid = str(out.at[row_idx, "candidate_id"])
            values.at[row_idx] = float(scores[cid]) - float(wt_score)

    out["mpnn_delta_nll"] = values
    return out
