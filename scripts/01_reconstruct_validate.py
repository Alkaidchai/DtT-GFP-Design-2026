#!/usr/bin/env python3
"""
01_reconstruct_validate.py — reconstruction data reconstruction & validation.

Workflow:
  - Reads GFP_data.xlsx (sheets: brightness + beforetopseqs) and refs.fasta.
  - Canonical 0-based mutation parser.
  - Handles `*N{AA}` stop-extension tokens where N == len(WT).
  - Output: data/reconstructed.parquet (one row per training measurement),
           data/beforetopseqs.parquet (20 historical top seqs, no labels),
           data/reconstruction_report.txt (human-readable summary),
           manifest entry under run_manifest.json::scripts_run.

Validation contracts:
  (a) WT residue at each declared substitution position matches.
  (b) Stop-extension tokens (*N{AA} with N==len(WT)) append AA → (len(WT)+1)-aa seq.
  (c) Reconstructed length is len(WT) for substitution-only rows;
      len(WT)+1 for rows containing a stop-extension token.
  (d) All chars in 20-AA alphabet (final reconstructed sequence).
  (e) 100% of 141,572 rows reconstruct successfully (no None).
  (f) Reconstructed dataset has 141,572 rows and ~141,570 unique sequences.

Usage:
  python scripts/01_reconstruct_validate.py \
    --in data/competition/GFP_data.xlsx \
    --refs data/refs.fasta \
    --out data/reconstructed.parquet \
    --top-seqs-out data/beforetopseqs.parquet \
    --report data/reconstruction_report.txt \
    --manifest manifest/run_manifest.json
"""

from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')
MUT_TOKEN_RE = re.compile(r'^([A-Z*])(\d+)([A-Z*])$')


# ---------------------------------------------------------------------------
# Reference / I/O
# ---------------------------------------------------------------------------

def parse_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    cur, buf = None, []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('>'):
            if cur is not None:
                out[cur] = ''.join(buf)
            cur = s[1:].split()[0]
            buf = []
        else:
            buf.append(s)
    if cur is not None:
        out[cur] = ''.join(buf)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def write_parquet_safe(df, dest_path):
    """Write a compressed parquet file to a normal local filesystem."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest_path, index=False, compression='zstd')



# ---------------------------------------------------------------------------
# Canonical mutation parser
# ---------------------------------------------------------------------------

def apply_muts_0based(wt: str, mut_str: str) -> tuple[str | None, bool, str]:
    """
    Apply a `:`-separated mutation token list to `wt` using 0-based positions.

    Returns (reconstructed_sequence_or_None, has_stop_extension, failure_reason).
    - For 'WT', returns (wt, False, '').
    - For valid `*N{AA}` where N==len(wt) and AA is standard, appends AA → len(wt)+1.
    - On any inconsistency, returns (None, _, '<reason>').
    """
    if mut_str == 'WT' or (isinstance(mut_str, float) and pd.isna(mut_str)):
        return (wt, False, '') if mut_str == 'WT' else (None, False, 'NaN_mutation_string')

    seq = list(wt)
    stop_ext_aa: str | None = None
    has_stop_ext = False
    seen_positions: set[int] = set()

    tokens = str(mut_str).split(':')
    for tok in tokens:
        mt = MUT_TOKEN_RE.match(tok)
        if not mt:
            return None, has_stop_ext, f'bad_token:{tok}'
        wt_aa, pos_str, new_aa = mt.group(1), mt.group(2), mt.group(3)
        pos = int(pos_str)

        # Stop-extension branch: `*N{AA}` with N == len(wt). Append AA to extend by 1.
        if wt_aa == '*':
            if pos != len(wt):
                return None, has_stop_ext, f'stop_ext_position_mismatch:{tok}_vs_wtlen{len(wt)}'
            if new_aa not in STANDARD_AA:
                return None, has_stop_ext, f'stop_ext_nonstandard_aa:{tok}'
            if has_stop_ext:
                return None, has_stop_ext, f'multiple_stop_extensions:{tok}'
            stop_ext_aa = new_aa
            has_stop_ext = True
            continue

        # Substitution branch.
        if pos >= len(seq):
            return None, has_stop_ext, f'pos_out_of_range:{tok}_vs_wtlen{len(wt)}'
        if seq[pos] != wt_aa:
            return None, has_stop_ext, f'wt_mismatch:{tok}_actual{seq[pos]}_at_pos{pos}'
        if new_aa not in STANDARD_AA and new_aa != '*':
            return None, has_stop_ext, f'nonstandard_aa:{tok}'
        if new_aa == '*':
            return None, has_stop_ext, f'internal_stop_codon:{tok}'
        if pos in seen_positions:
            return None, has_stop_ext, f'duplicate_position:{tok}'
        seen_positions.add(pos)
        seq[pos] = new_aa

    result = ''.join(seq)
    if has_stop_ext:
        result += stop_ext_aa  # type: ignore[operator]

    # Final alphabet check on full reconstructed sequence.
    if any(c not in STANDARD_AA for c in result):
        return None, has_stop_ext, f'final_alphabet_bad:{set(result)-STANDARD_AA}'

    return result, has_stop_ext, ''


def n_muts_of(mut_str: str) -> int:
    """Count mutation tokens, treating 'WT' as 0 and stop-extensions as +1."""
    if mut_str == 'WT' or pd.isna(mut_str):
        return 0
    return len(str(mut_str).split(':'))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def reconstruct(input_xlsx: Path, refs: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run reconstruction; return (training_df, beforetopseqs_df, report_dict)."""
    train = pd.read_excel(input_xlsx, sheet_name='brightness')
    top = pd.read_excel(input_xlsx, sheet_name='beforetopseqs')

    expected = {'aaMutations', 'GFP type', 'Brightness'}
    missing = expected - set(train.columns)
    if missing:
        raise ValueError(f'GFP_data.xlsx::brightness missing columns: {missing}')

    train = train.rename(columns={'aaMutations': 'mutation_str',
                                  'GFP type': 'parent',
                                  'Brightness': 'log10_brightness'})

    unknown_parents = set(train['parent'].unique()) - set(refs.keys())
    if unknown_parents:
        raise ValueError(f'Unknown parents in brightness sheet: {unknown_parents}')

    seqs: list[str | None] = []
    failures: list[tuple[int, str, str, str]] = []     # (row_idx, parent, mut, reason)
    has_stop_exts: list[bool] = []
    n_muts_list: list[int] = []

    for i, row in train.iterrows():
        parent = row['parent']
        mut = row['mutation_str']
        wt = refs[parent]
        seq, has_ext, reason = apply_muts_0based(wt, mut)
        seqs.append(seq)
        has_stop_exts.append(has_ext)
        n_muts_list.append(n_muts_of(mut))
        if seq is None:
            failures.append((int(i), parent, str(mut), reason))

    train['sequence'] = seqs
    train['has_stop_extension'] = has_stop_exts
    train['n_muts'] = n_muts_list
    train['seq_len'] = [len(s) if s else None for s in seqs]

    # Report counters
    n_total = len(train)
    n_fail = sum(1 for s in seqs if s is None)
    n_success = n_total - n_fail
    n_stop_ext = sum(has_stop_exts)
    n_unique = train['sequence'].nunique(dropna=True)

    # Per-parent counts
    per_parent = (train.groupby('parent', dropna=False)
                       .agg(rows=('mutation_str', 'size'),
                            stop_exts=('has_stop_extension', 'sum'),
                            wt_log10=('log10_brightness',
                                       lambda s: float(s[train.loc[s.index, 'mutation_str']=='WT'].iloc[0])
                                       if (train.loc[s.index, 'mutation_str']=='WT').any() else None),
                            n_muts_min=('n_muts', 'min'),
                            n_muts_max=('n_muts', 'max'))
                       .reset_index())

    report: dict = {
        'n_rows_total': int(n_total),
        'n_rows_reconstructed': int(n_success),
        'n_rows_failed': int(n_fail),
        'n_stop_extension_rows': int(n_stop_ext),
        'n_unique_sequences': int(n_unique),
        'per_parent': per_parent.to_dict(orient='records'),
        'failure_examples': failures[:20],
        'n_failures_total': len(failures),
    }

    return train, top, report


def write_report_txt(report: dict, refs: dict[str, str], out_path: Path) -> None:
    lines: list[str] = []
    lines.append('GFP data reconstruction report')
    lines.append('=' * 60)
    lines.append(f"Total rows:           {report['n_rows_total']:,}")
    lines.append(f"Reconstructed:        {report['n_rows_reconstructed']:,}")
    lines.append(f"Failed:               {report['n_rows_failed']:,}")
    lines.append(f"Stop-extension rows:  {report['n_stop_extension_rows']:,}")
    lines.append(f"Unique sequences:     {report['n_unique_sequences']:,}")
    lines.append('')
    lines.append('Reference sequence lengths (parent → WT length):')
    for k, v in refs.items():
        lines.append(f"  {k:<10} {len(v)} aa")
    lines.append('')
    lines.append('Per-parent breakdown:')
    lines.append(f"  {'parent':<10} {'rows':>8} {'stop_exts':>10} {'WT log10':>10} {'n_muts range':>15}")
    for r in report['per_parent']:
        wt_disp = f"{r['wt_log10']:.6f}" if r.get('wt_log10') is not None else 'n/a'
        n_range = f"{r['n_muts_min']}–{r['n_muts_max']}"
        lines.append(f"  {r['parent']:<10} {r['rows']:>8,d} {r['stop_exts']:>10,d} {wt_disp:>10} {n_range:>15}")
    lines.append('')
    if report['n_failures_total']:
        lines.append(f"FIRST 20 FAILURE EXAMPLES (of {report['n_failures_total']}):")
        for row_idx, parent, mut, reason in report['failure_examples']:
            lines.append(f"  row={row_idx:>7d}  parent={parent:<10}  mut={mut:<40}  reason={reason}")
    else:
        lines.append('NO RECONSTRUCTION FAILURES.')
    out_path.write_text('\n'.join(lines) + '\n')


def assert_contract(report: dict, refs: dict[str, str], train: pd.DataFrame) -> list[str]:
    """Run reconstruction contracts; return an empty list on success."""
    failures: list[str] = []

    # (a) WT residue match: implicitly enforced inside apply_muts_0based (would
    #     have returned None otherwise). Equivalent to "0 failures".
    if report['n_rows_failed']:
        failures.append(f"(a) wt-mismatch / parser failures: {report['n_rows_failed']} rows")

    # (b) Stop-extension: at least one row should have has_stop_extension=True (we
    #     expect 298+52+78 = 428 per workflow summary; tolerate exact count check
    #     against workflow expectation in (b1) below).
    if report['n_stop_extension_rows'] == 0:
        failures.append('(b) no stop-extension rows detected (expected ~428)')
    expected_total_stop = 428
    if report['n_stop_extension_rows'] != expected_total_stop:
        failures.append(
            f'(b1) stop-extension count {report["n_stop_extension_rows"]} != expected {expected_total_stop}'
        )

    # (c) Length per row: substitution-only → len(WT); with stop-ext → len(WT)+1.
    wt_lens = {p: len(s) for p, s in refs.items()}
    bad_len = train[
        (train['sequence'].notna())
        & (~train['has_stop_extension'])
        & (train['seq_len'] != train['parent'].map(wt_lens))
    ]
    if len(bad_len):
        failures.append(f"(c) {len(bad_len)} substitution-only rows have wrong length")
    bad_len_ext = train[
        (train['sequence'].notna())
        & (train['has_stop_extension'])
        & (train['seq_len'] != train['parent'].map(wt_lens) + 1)
    ]
    if len(bad_len_ext):
        failures.append(f"(c-ext) {len(bad_len_ext)} stop-extension rows have wrong length")

    # (d) Alphabet: covered inside apply_muts_0based; re-check finals.
    bad_alpha = [s for s in train['sequence'].dropna().tolist()
                 if any(c not in STANDARD_AA for c in s)]
    if bad_alpha:
        failures.append(f'(d) {len(bad_alpha)} sequences contain non-standard chars')

    # (e) 100% reconstruction.
    if report['n_rows_total'] != report['n_rows_reconstructed']:
        failures.append(f"(e) reconstructed {report['n_rows_reconstructed']} of {report['n_rows_total']}")

    # (f) Expected totals.
    if report['n_rows_total'] != 141_572:
        failures.append(f"(f) row count {report['n_rows_total']} != 141572")
    if report['n_unique_sequences'] < 141_500:
        failures.append(f"(f) unique sequences {report['n_unique_sequences']} below expected ~141,570")

    return failures


def update_manifest(manifest_path: Path, entry: dict) -> None:
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
    else:
        m = {
            'session_id': 'gfp-design-2026-06-24',
            'inputs': [], 'seeds': {'numpy': 42, 'torch': 42},
            'model_versions': {}, 'scripts_run': []
        }
    m.setdefault('scripts_run', []).append(entry)
    payload = json.dumps(m, indent=2, default=str)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(payload, encoding='utf-8')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='in_xlsx', required=True, type=Path)
    ap.add_argument('--refs', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path, help='reconstructed.parquet')
    ap.add_argument('--top-seqs-out', required=True, type=Path)
    ap.add_argument('--report', required=True, type=Path)
    ap.add_argument('--manifest', required=True, type=Path)
    args = ap.parse_args()

    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat()

    refs = parse_fasta(args.refs)
    expected_parents = {'sfGFP', 'avGFP', 'amacGFP', 'cgreGFP', 'ppluGFP'}
    if set(refs.keys()) != expected_parents:
        print(f'ERROR: refs.fasta parents {set(refs.keys())} != {expected_parents}', file=sys.stderr)
        return 2

    train, top, report = reconstruct(args.in_xlsx, refs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.top_seqs_out.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    train_clean = train.drop(columns=['seq_len'])  # redundant; recoverable from sequence
    write_parquet_safe(train_clean, args.out)
    write_parquet_safe(top, args.top_seqs_out)

    write_report_txt(report, refs, args.report)

    # Contract asserts (the hard gate)
    failures = assert_contract(report, refs, train)
    ok = (len(failures) == 0)

    ended = datetime.now(timezone.utc).isoformat()
    wall = time.time() - t0
    entry = {
        'script': '01_reconstruct_validate.py',
        'started': started, 'ended': ended, 'wall_seconds': round(wall, 2),
        'cmd': ' '.join(sys.argv),
        'exit_code': 0 if ok else 1,
        'outputs': [str(args.out), str(args.top_seqs_out), str(args.report)],
        'input_sha256': {
            str(args.in_xlsx): sha256(args.in_xlsx),
            str(args.refs): sha256(args.refs),
        },
        'reconstruction_summary': {
            'n_rows_total': report['n_rows_total'],
            'n_rows_reconstructed': report['n_rows_reconstructed'],
            'n_stop_extension_rows': report['n_stop_extension_rows'],
            'n_unique_sequences': report['n_unique_sequences'],
            'contract_failures': failures,
        }
    }
    update_manifest(args.manifest, entry)

    print(f"Reconstruction: {report['n_rows_reconstructed']}/{report['n_rows_total']} rows "
          f"(wall {wall:.1f}s); stop-extension: {report['n_stop_extension_rows']}; "
          f"unique: {report['n_unique_sequences']}")
    if failures:
        print('CONTRACT FAILURES:')
        for f in failures:
            print(f'  - {f}')
        return 1
    print('All §1.4 contract asserts passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
