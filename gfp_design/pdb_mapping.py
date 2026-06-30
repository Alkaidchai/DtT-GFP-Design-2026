"""Map ThermoMPNN structure-index positions onto reference sequences."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def pdb_chain_sequence(path: str | Path, chain: str = "A") -> str:
    """Extract unique standard residues from ATOM records in file order."""
    residues: list[str] = []
    seen: set[tuple[str, str]] = set()
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  ") or len(line) < 27:
            continue
        if line[21].strip() != chain:
            continue
        alt = line[16].strip()
        if alt not in ("", "A"):
            continue
        key = (line[22:26].strip(), line[26].strip())
        if key in seen:
            continue
        aa = AA3.get(line[17:20].strip().upper())
        if aa is None:
            continue
        seen.add(key)
        residues.append(aa)
    if not residues:
        raise ValueError(f"No standard residues found for chain {chain} in {path}")
    return "".join(residues)


def align_structure_to_reference(structure: str, reference: str) -> dict[int, int]:
    """Return ``structure_index_0based -> reference_index_0based``.

    A deterministic Needleman-Wunsch alignment is sufficient for the short,
    highly homologous GFP structures and also handles unresolved terminal or
    internal residues.
    """
    n, m = len(structure), len(reference)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0], trace[i][0] = -2 * i, "U"
    for j in range(1, m + 1):
        score[0][j], trace[0][j] = -2 * j, "L"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = score[i - 1][j - 1] + (2 if structure[i - 1] == reference[j - 1] else -1)
            up = score[i - 1][j] - 2
            left = score[i][j - 1] - 2
            best = max(diag, up, left)
            score[i][j] = best
            trace[i][j] = "D" if diag == best else ("U" if up == best else "L")
    mapping: dict[int, int] = {}
    i, j = n, m
    while i or j:
        step = trace[i][j]
        if step == "D":
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif step == "U":
            i -= 1
        else:
            j -= 1
    return mapping


def normalize_thermompnn_ssm(
    raw_csv: str | Path,
    pdb_path: str | Path,
    reference_sequence: str,
    *,
    chain: str = "A",
) -> pd.DataFrame:
    """Convert upstream ThermoMPNN positions to 1-based reference positions."""
    raw = pd.read_csv(raw_csv)
    required = {"position", "mutation", "ddG_pred"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Raw ThermoMPNN table missing columns: {sorted(missing)}")
    structure = pdb_chain_sequence(pdb_path, chain=chain)
    mapping = align_structure_to_reference(structure, reference_sequence)
    rows = []
    for row in raw.itertuples(index=False):
        struct_idx = int(row.position)
        ref_idx = mapping.get(struct_idx)
        if ref_idx is None:
            continue
        rows.append(
            {
                "position": ref_idx + 1,
                "from_aa": reference_sequence[ref_idx],
                "to_aa": str(row.mutation),
                "ddg_pred": float(row.ddG_pred),
            }
        )
    return pd.DataFrame(rows).drop_duplicates(["position", "to_aa"], keep="first")
