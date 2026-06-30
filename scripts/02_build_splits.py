#!/usr/bin/env python3
"""
02_build_splits.py — deterministic split builder.

Produces row-index-based deterministic splits, one parquet per
(parent, strategy) pair, plus a JSON summary per (parent, strategy)
with full fold metadata.

Strategies:
  - leave_n_out:           N ∈ {1, 2, 3}. Folds = {fold_1, fold_2, fold_3}.
                           Held-out row at fold_k = row with n_muts == k.
                           Rows with n_muts ∉ {1,2,3} → fold = -1 (train-only).
                           Used by Phase-2 health gates.
  - leave_pos_out:         Top-20 positions per parent by row-coverage.
                           Folds = {fold_0 .. fold_19}.
                           A row goes to the highest-priority position's
                           fold among the top-20 positions it mutates
                           (priority = position rank in top-20).
                           Rows that mutate none of the top-20 → fold = -1.
                           Used by Phase-2 health gates.
  - leave_count_bin_out:   bins = {1}, {2}, {3}, {4,5}, {6,7,8}.
                           Folds = {fold_1, fold_2, fold_3, fold_4_5, fold_6_8}.
                           Rows with n_muts ≥ 9 OR n_muts == 0 → fold = -1.
                           Used by LCB calibration §3.3.A.1.

Output files (per parent, per strategy):
  splits/{parent}_{strategy}.parquet — cols: (row_id int64, fold int64)
  splits/{parent}_{strategy}_summary.json — per-fold row counts + metadata

Summary CSV (top-level output directory):
  splits_summary.csv — one row per (parent, strategy, fold)

Usage:
  python 02_build_splits.py \
    --in data/reconstructed.parquet \
    --strategy leave_n_out,leave_pos_out,leave_count_bin_out \
    --seed 42 \
    --out data/splits/ \
    --summary-csv work/splits_summary.csv \
    --manifest manifest/run_manifest.json

Exit code: 0 = all contracts pass; 1 = contract violation (printed to stderr).
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

PARENTS = ('avGFP', 'amacGFP', 'cgreGFP', 'ppluGFP')   # NO sfGFP (no DMS data)
SEED_DEFAULT = 42
LEAVE_N_OUT_NS = (1, 2, 3)
LCB_BINS = (
    ('1',   (1, 1)),
    ('2',   (2, 2)),
    ('3',   (3, 3)),
    ('4_5', (4, 5)),
    ('6_8', (6, 8)),
)
LCB_FOLD_NAMES = tuple(name for name, _ in LCB_BINS)
TOP_K_POSITIONS = 20
MIN_TRAIN_ROWS = 500

MUT_TOKEN_RE = re.compile(r'^([A-Z*])(\d+)([A-Z*])$')


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_parquet_safe(df: pd.DataFrame, dest_path) -> None:
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest_path, index=False, compression='zstd')


def write_json_safe(obj: dict, dest_path) -> None:
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, default=str)
    dest_path.write_text(payload, encoding='utf-8')


def write_csv_safe(df: pd.DataFrame, dest_path) -> None:
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_path, index=False)


def positions_in_row(mut_str) -> list[int]:
    """Return list of 0-based mutation positions for a row's mutation_str."""
    if mut_str == 'WT' or pd.isna(mut_str):
        return []
    out = []
    for tok in str(mut_str).split(':'):
        m = MUT_TOKEN_RE.match(tok)
        if m:
            out.append(int(m.group(2)))
    return out


def update_manifest_safe(manifest_path: Path, entry: dict) -> None:
    """Append ``entry`` to ``manifest['scripts_run']``."""
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
    else:
        m = {
            'session_id': 'gfp-design-2026-06-24',
            'inputs': [], 'seeds': {'numpy': SEED_DEFAULT, 'torch': SEED_DEFAULT},
            'model_versions': {}, 'scripts_run': []
        }
    m.setdefault('scripts_run', []).append(entry)
    write_json_safe(m, manifest_path)


# -----------------------------------------------------------------------------
# Strategy 1 — leave_n_out (N ∈ {1, 2, 3}); used by Phase-2 health gates only
# -----------------------------------------------------------------------------

def build_leave_n_out(df_parent: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    """fold k ∈ {1, 2, 3} ⇔ n_muts == k. fold == -1 ⇔ n_muts ∉ {1,2,3}.

    Each held-out row appears once. Train-set per fold = all rows with
    n_muts != k (i.e. train includes both other n_muts and the -1 rows).
    """
    folds = np.where(
        df_parent['n_muts'].isin(LEAVE_N_OUT_NS),
        df_parent['n_muts'].astype('int64'),
        -1,
    ).astype(np.int64)
    out_df = pd.DataFrame({
        'row_id': df_parent['row_id'].to_numpy().astype(np.int64),
        'fold':   folds,
    })

    # Summary
    n_total = len(df_parent)
    n_train_only = int((out_df['fold'] == -1).sum())
    per_fold = {}
    for n in LEAVE_N_OUT_NS:
        n_held = int((out_df['fold'] == n).sum())
        n_train = n_total - n_held
        per_fold[f'fold_{n}'] = {
            'held_out_n_muts': n,
            'n_held_out': n_held,
            'n_train': n_train,
        }
    summary = {
        'strategy': 'leave_n_out',
        'seed': seed,
        'n_rows_total': n_total,
        'n_train_only_rows': n_train_only,
        'n_folds': len(LEAVE_N_OUT_NS),
        'per_fold': per_fold,
    }
    return out_df, summary


# -----------------------------------------------------------------------------
# Strategy 2 — leave_pos_out (top-20 effect positions per parent)
# -----------------------------------------------------------------------------

def build_leave_pos_out(df_parent: pd.DataFrame, seed: int,
                        k: int = TOP_K_POSITIONS) -> tuple[pd.DataFrame, dict]:
    """fold f ∈ {0..k-1} = the f-th most-covered position (deterministic order).
    fold == -1 ⇔ row mutates none of the top-k positions.

    A row that mutates several top-k positions is assigned to its
    HIGHEST-PRIORITY top-k position (smallest position rank). This keeps
    each held-out row in exactly one fold.
    """
    pos_count: Counter[int] = Counter()
    row_positions: list[list[int]] = []
    for ms in df_parent['mutation_str']:
        ps = positions_in_row(ms)
        row_positions.append(ps)
        for p in set(ps):
            pos_count[p] += 1

    # Deterministic top-k by (count desc, position asc) tiebreak
    top_k = sorted(pos_count.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    top_positions = [p for p, _ in top_k]
    pos_to_fold = {p: i for i, p in enumerate(top_positions)}

    folds = np.full(len(df_parent), -1, dtype=np.int64)
    for i, ps in enumerate(row_positions):
        best_rank = None
        for p in ps:
            r = pos_to_fold.get(p)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
        if best_rank is not None:
            folds[i] = best_rank

    out_df = pd.DataFrame({
        'row_id': df_parent['row_id'].to_numpy().astype(np.int64),
        'fold':   folds,
    })

    n_total = len(df_parent)
    per_fold = {}
    for i, p in enumerate(top_positions):
        n_held = int((out_df['fold'] == i).sum())
        per_fold[f'fold_{i}'] = {
            'position_0based': int(p),
            'n_rows_covering_position': int(pos_count[p]),
            'n_held_out': n_held,
            'n_train': n_total - n_held,
        }
    summary = {
        'strategy': 'leave_pos_out',
        'seed': seed,
        'top_k': k,
        'n_rows_total': n_total,
        'n_train_only_rows': int((out_df['fold'] == -1).sum()),
        'n_folds': len(top_positions),
        'top_positions_0based': top_positions,
        'per_fold': per_fold,
    }
    return out_df, summary


# -----------------------------------------------------------------------------
# Strategy 3 — leave_count_bin_out (Round-8/9: bins {1},{2},{3},{4-5},{6-8})
# -----------------------------------------------------------------------------

# Map fold name → integer fold ID for compact parquet storage.
LCB_NAME_TO_INT = {name: i + 1 for i, name in enumerate(LCB_FOLD_NAMES)}
LCB_INT_TO_NAME = {v: k for k, v in LCB_NAME_TO_INT.items()}


def build_leave_count_bin_out(df_parent: pd.DataFrame,
                              seed: int) -> tuple[pd.DataFrame, dict]:
    """fold ∈ {1..5} maps to {'1','2','3','4_5','6_8'} via LCB_NAME_TO_INT.
    fold == -1 ⇔ n_muts == 0 (WT) OR n_muts ≥ 9 (Round-9 train-only).
    """
    n_muts = df_parent['n_muts'].to_numpy()
    folds = np.full(len(df_parent), -1, dtype=np.int64)
    for name, (lo, hi) in LCB_BINS:
        mask = (n_muts >= lo) & (n_muts <= hi)
        folds[mask] = LCB_NAME_TO_INT[name]

    out_df = pd.DataFrame({
        'row_id': df_parent['row_id'].to_numpy().astype(np.int64),
        'fold':   folds,
    })

    n_total = len(df_parent)
    per_fold = {}
    for name, (lo, hi) in LCB_BINS:
        fid = LCB_NAME_TO_INT[name]
        n_held = int((out_df['fold'] == fid).sum())
        per_fold[f'fold_{name}'] = {
            'fold_id': fid,
            'bin_label': name,
            'n_muts_range': [lo, hi],
            'n_held_out': n_held,
            'n_train': n_total - n_held,
        }
    summary = {
        'strategy': 'leave_count_bin_out',
        'seed': seed,
        'bins': [{'name': n, 'range': r} for n, r in LCB_BINS],
        'fold_id_map': LCB_NAME_TO_INT,
        'n_rows_total': n_total,
        'n_train_only_rows': int((out_df['fold'] == -1).sum()),
        'n_train_only_breakdown': {
            'n_muts_eq_0': int((n_muts == 0).sum()),
            'n_muts_ge_9': int((n_muts >= 9).sum()),
        },
        'n_folds': len(LCB_BINS),
        'per_fold': per_fold,
        'note_round9': (
            'n_muts >= 9 rows are kept in every training fold but '
            'NEVER appear in any held-out test set'
        ),
    }
    return out_df, summary


# -----------------------------------------------------------------------------
# Contract checks
# -----------------------------------------------------------------------------

def check_contract(df_parent: pd.DataFrame,
                   strategy: str,
                   out_df: pd.DataFrame,
                   summary: dict) -> list[str]:
    """Run the asserts and return any failure messages (empty = pass)."""
    fails: list[str] = []

    # (f) every row appears in exactly one (parent, strategy) bucket
    if len(out_df) != len(df_parent):
        fails.append(f'(f) out_df has {len(out_df)} rows, expected {len(df_parent)}')
    if out_df['row_id'].duplicated().any():
        fails.append('(f) duplicate row_id in out_df')

    # (h) each held-out row appears exactly once
    held_out = out_df[out_df['fold'] != -1]
    if held_out['row_id'].duplicated().any():
        fails.append('(h) held-out row_id appears more than once')

    # (e) each split (= training set per fold) has >= 500 rows
    n_total = len(df_parent)
    for fold_name, fold_meta in summary['per_fold'].items():
        n_train = fold_meta.get('n_train', n_total - fold_meta.get('n_held_out', 0))
        if n_train < MIN_TRAIN_ROWS:
            fails.append(f'(e) {strategy} {fold_name}: n_train={n_train} < {MIN_TRAIN_ROWS}')

    # (a) NO random split anywhere — we never sampled randomly in any strategy.
    #     Verify by deterministic-replay: re-run build_* and compare.
    #     (Done at the caller level by running twice with the same input.)

    # Strategy-specific extras
    if strategy == 'leave_n_out':
        # (b) train/test n_muts disjoint
        merged = out_df.merge(df_parent[['row_id', 'n_muts']], on='row_id', how='left')
        for n in LEAVE_N_OUT_NS:
            held_n_muts = set(merged[merged['fold'] == n]['n_muts'].unique())
            if held_n_muts != {n}:
                fails.append(f'(b) leave_n_out fold_{n}: held-out n_muts = {held_n_muts}, expected {{{n}}}')

    elif strategy == 'leave_pos_out':
        # (c) train/test position-disjoint at the FOLD level
        # Each fold's held-out rows must all mutate that fold's top-k position.
        # (They may mutate OTHER positions too, but the fold's position is the
        # "owned" one.)
        merged = out_df.merge(df_parent[['row_id', 'mutation_str']], on='row_id', how='left')
        for i, fold_meta in enumerate(summary['per_fold'].values()):
            target_pos = fold_meta['position_0based']
            held = merged[merged['fold'] == i]
            for _, row in held.iterrows():
                ps = positions_in_row(row['mutation_str'])
                if target_pos not in ps:
                    fails.append(f'(c) leave_pos_out fold_{i} (pos {target_pos}): held row {row["row_id"]} does not mutate position {target_pos}')
                    break  # one example per fold is enough

    elif strategy == 'leave_count_bin_out':
        # (d) train/test n_muts disjoint at the BIN level
        merged = out_df.merge(df_parent[['row_id', 'n_muts']], on='row_id', how='left')
        for bin_name, (lo, hi) in LCB_BINS:
            fid = LCB_NAME_TO_INT[bin_name]
            held_n_muts = set(merged[merged['fold'] == fid]['n_muts'].unique())
            expected = set(range(lo, hi + 1))
            if held_n_muts and not held_n_muts.issubset(expected):
                fails.append(
                    f'(d) leave_count_bin_out fold_{bin_name}: held-out '
                    f'n_muts = {sorted(held_n_muts)}, expected subset of {sorted(expected)}'
                )

        # Round-9: rows with n_muts >= 9 must NEVER be held out
        ge9_held = merged[(merged['n_muts'] >= 9) & (merged['fold'] != -1)]
        if len(ge9_held) > 0:
            fails.append(f'(Round9) leave_count_bin_out: {len(ge9_held)} rows with n_muts >= 9 are held out (should all be -1)')

    return fails


# -----------------------------------------------------------------------------
# Determinism check — strategies are pure functions of the input + seed.
# Run each strategy twice and compare.
# -----------------------------------------------------------------------------

def check_determinism(df_parent: pd.DataFrame, strategy: str, seed: int) -> bool:
    if strategy == 'leave_n_out':
        a, _ = build_leave_n_out(df_parent, seed)
        b, _ = build_leave_n_out(df_parent, seed)
    elif strategy == 'leave_pos_out':
        a, _ = build_leave_pos_out(df_parent, seed)
        b, _ = build_leave_pos_out(df_parent, seed)
    elif strategy == 'leave_count_bin_out':
        a, _ = build_leave_count_bin_out(df_parent, seed)
        b, _ = build_leave_count_bin_out(df_parent, seed)
    else:
        raise ValueError(f'unknown strategy: {strategy}')
    return a.equals(b)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

STRATEGY_BUILDERS = {
    'leave_n_out':            build_leave_n_out,
    'leave_pos_out':          build_leave_pos_out,
    'leave_count_bin_out':    build_leave_count_bin_out,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='in_parquet', required=True, type=Path,
                    help='reconstructed.parquet from 01_reconstruct_validate.py')
    ap.add_argument('--strategy', default='leave_n_out,leave_pos_out,leave_count_bin_out',
                    help='Comma-separated list of strategies')
    ap.add_argument('--seed', type=int, default=SEED_DEFAULT)
    ap.add_argument('--out', dest='out_dir', required=True, type=Path,
                    help='Output directory for per-parent split parquets')
    ap.add_argument('--summary-csv', dest='summary_csv', type=Path, default=None,
                    help='Optional CSV summary destination')
    ap.add_argument('--manifest', type=Path, default=None)
    args = ap.parse_args()

    if not args.in_parquet.exists():
        print(f'ERROR: reconstructed parquet not found: {args.in_parquet}', file=sys.stderr)
        return 2

    strategies = [s.strip() for s in args.strategy.split(',') if s.strip()]
    for s in strategies:
        if s not in STRATEGY_BUILDERS:
            print(f'ERROR: unknown strategy: {s}', file=sys.stderr)
            return 2

    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    df = pd.read_parquet(args.in_parquet)
    if 'row_id' not in df.columns:
        df = df.reset_index(drop=True).reset_index().rename(columns={'index': 'row_id'})
    # Lock dtype
    df['row_id'] = df['row_id'].astype(np.int64)

    summary_rows: list[dict] = []
    all_failures: dict[str, list[str]] = {}

    for parent in PARENTS:
        sub = df[df['parent'] == parent].copy()
        if len(sub) == 0:
            print(f'WARNING: no rows for parent={parent}', file=sys.stderr)
            continue
        for strategy in strategies:
            t_strat = time.time()
            builder = STRATEGY_BUILDERS[strategy]
            out_df, summary = builder(sub, args.seed)

            # Determinism check (cheap)
            if not check_determinism(sub, strategy, args.seed):
                msg = f'NON-DETERMINISTIC: {parent}/{strategy} produced different folds on replay'
                all_failures[f'{parent}/{strategy}'] = [msg]
                print(f'ERROR: {msg}', file=sys.stderr)
                continue

            # Contract checks
            fails = check_contract(sub, strategy, out_df, summary)
            if fails:
                all_failures[f'{parent}/{strategy}'] = fails

            # Persist
            parquet_path = args.out_dir / f'{parent}_{strategy}.parquet'
            json_path    = args.out_dir / f'{parent}_{strategy}_summary.json'
            write_parquet_safe(out_df, parquet_path)
            # Augment summary with parent + timings
            summary['parent'] = parent
            summary['wall_seconds'] = round(time.time() - t_strat, 3)
            summary['output_parquet'] = str(parquet_path)
            write_json_safe(summary, json_path)

            # Build summary-CSV rows
            for fold_name, fold_meta in summary['per_fold'].items():
                summary_rows.append({
                    'parent':            parent,
                    'strategy':          strategy,
                    'fold_name':         fold_name,
                    'n_held_out':        fold_meta['n_held_out'],
                    'n_train':           fold_meta['n_train'],
                    'detail':            json.dumps({k: v for k, v in fold_meta.items()
                                                    if k not in ('n_held_out', 'n_train')}),
                })

            print(f'  {parent}/{strategy}: {sum(fold_meta["n_held_out"] for fold_meta in summary["per_fold"].values())} held-out across {summary["n_folds"]} folds (train-only: {summary["n_train_only_rows"]}, wall {summary["wall_seconds"]}s)')

    # Summary CSV
    if args.summary_csv and summary_rows:
        write_csv_safe(pd.DataFrame(summary_rows), args.summary_csv)
        print(f'Summary CSV: {args.summary_csv} ({len(summary_rows)} rows)')

    # Manifest entry
    wall = time.time() - t0
    ended = datetime.now(timezone.utc).isoformat()
    if args.manifest:
        entry = {
            'script': '02_build_splits.py',
            'started': started, 'ended': ended, 'wall_seconds': round(wall, 2),
            'cmd': ' '.join(sys.argv),
            'exit_code': 0 if not all_failures else 1,
            'seed': args.seed,
            'strategies': strategies,
            'parents': list(PARENTS),
            'input_sha256': {str(args.in_parquet): sha256(args.in_parquet)},
            'outputs_dir': str(args.out_dir),
            'summary_csv': str(args.summary_csv) if args.summary_csv else None,
            'contract_failures': all_failures,
        }
        update_manifest_safe(args.manifest, entry)

    if all_failures:
        print('CONTRACT FAILURES:', file=sys.stderr)
        for k, v in all_failures.items():
            print(f'  [{k}]', file=sys.stderr)
            for msg in v: print(f'    - {msg}', file=sys.stderr)
        return 1

    print(f'\nAll splits PASSED contract checks (wall {wall:.1f}s).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
