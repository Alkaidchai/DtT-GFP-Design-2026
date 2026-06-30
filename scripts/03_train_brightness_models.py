#!/usr/bin/env python3
"""
03_train_brightness_models.py — per-parent brightness models.

v2 fix (WT recovery): Features encode the AA AT EVERY POSITION (not just the
mutated ones). WT row → WT-encoded vector; mutant row → WT residues at
unmutated positions + mutant residue at mutated positions. This eliminates
the "model collapses to dataset mean for WT" failure mode.

v2 speed: Features are built ONCE per parent and reused (with row slicing)
across the 5 LCB-fold refits.

For each parent (avGFP, amacGFP, cgreGFP, ppluGFP):

  1. Build features (additive one-hot at every position + top-K=200 pairs).
  2. Train ensemble of 3 models on full data:
       - Ridge baseline (additive)
       - Epistatic Ridge (additive + pair indicators)
       - LightGBM (additive)
  3. Ensemble prediction = mean.
  4. LCB calibration: per LCB fold, refit each model on (full data minus
     held-out rows), predict held-out, residual = y_true - mean_pred, q25.
     Scope = n_muts in [1, 8].
  5. Health gates: WT recovery, ensemble vs additive Spearman, MAE plots.

Usage:
  python 03_train_brightness_models.py \
    --reconstructed data/reconstructed.parquet \
    --splits-dir data/splits/ \
    --refs data/refs.fasta \
    --out models/ \
    --seed 42 --top-k-interactions 200 \
    --manifest manifest/run_manifest.json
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

import joblib
import lightgbm as lgb


PARENTS = ('avGFP', 'amacGFP', 'cgreGFP', 'ppluGFP')
SEED_DEFAULT = 42
AA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY*'
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}
RIDGE_ALPHA = 0.01
LGBM_PARAMS = dict(
    n_estimators=300, num_leaves=63, min_data_in_leaf=20,
    learning_rate=0.05, objective='regression_l2', n_jobs=-1, verbose=-1,
)
TOP_K_INTERACTIONS = 200
LCB_BIN_NAME_TO_INT = {'1': 1, '2': 2, '3': 3, '4_5': 4, '6_8': 5}
LCB_BIN_RANGES = {'1': (1, 1), '2': (2, 2), '3': (3, 3), '4_5': (4, 5), '6_8': (6, 8)}
WT_REC_TOL_LOG10 = 0.10
N_MUTS_SCOPE = (1, 8)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _stage_then_copy(write_fn, dest_path, suffix):
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    write_fn(dest_path)


def write_json_safe(obj, dest_path):
    payload = json.dumps(obj, indent=2, default=str)
    _stage_then_copy(lambda p: Path(p).write_text(payload), dest_path, '.json')


def write_joblib_safe(obj, dest_path):
    _stage_then_copy(lambda p: joblib.dump(obj, p, compress=3), dest_path, '.joblib')


def write_text_safe(text, dest_path):
    _stage_then_copy(lambda p: Path(p).write_text(text), dest_path, '.txt')


def write_csv_safe(df, dest_path):
    _stage_then_copy(lambda p: df.to_csv(p, index=False), dest_path, '.csv')


def update_manifest_safe(manifest_path, entry):
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
    else:
        m = {'session_id': 'gfp-design-2026-06-24', 'inputs': [],
             'seeds': {'numpy': SEED_DEFAULT, 'torch': SEED_DEFAULT},
             'model_versions': {}, 'scripts_run': []}
    m.setdefault('scripts_run', []).append(entry)
    write_json_safe(m, manifest_path)


MUT_RE = re.compile(r'^([A-Z*])(\d+)([A-Z*])$')


def parse_mutations(mut_str):
    if pd.isna(mut_str) or mut_str == 'WT':
        return []
    out = []
    for tok in str(mut_str).split(':'):
        m = MUT_RE.match(tok)
        if m:
            out.append((int(m.group(2)), m.group(3)))
    return out


def load_wt_sequences(refs_path):
    wts = {}
    cur_name = None
    cur_seq = []
    for line in refs_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if cur_name:
                wts[cur_name] = ''.join(cur_seq)
            header = line[1:].strip().split('|')[0].strip()
            cur_name = header
            cur_seq = []
        else:
            cur_seq.append(line)
    if cur_name:
        wts[cur_name] = ''.join(cur_seq)
    return wts


def additive_feature_index(wt_len):
    n_aa = len(AA_ALPHABET)
    idx_map = {}
    for p in range(wt_len):
        for aa, ai in AA_TO_IDX.items():
            idx_map[(p, aa)] = p * n_aa + ai
    return wt_len * n_aa, idx_map


def build_additive_sparse_full(df, wt_seq, idx_map):
    """v2: encode the AA at EVERY position (wt_len non-zeros per row).

    For each row, walk the WT sequence and either:
      - set (pos, mutated_aa) = 1 if the row has a mutation at this pos
      - set (pos, wt_aa) = 1 otherwise
    """
    wt_len = len(wt_seq)
    n_features = wt_len * len(AA_ALPHABET)
    n_rows = len(df)

    # Pre-allocate
    rows = np.empty(n_rows * wt_len, dtype=np.int32)
    cols = np.empty(n_rows * wt_len, dtype=np.int32)

    # Default cols = WT row template (same wt_len ints, one per position)
    wt_template = np.array([idx_map[(p, wt_seq[p])] for p in range(wt_len)], dtype=np.int32)
    pos_arange = np.arange(wt_len, dtype=np.int32)

    nz_idx = 0
    for i, ms in enumerate(df['mutation_str'].to_numpy()):
        # Start with WT template
        cur = wt_template.copy()
        if not (pd.isna(ms) or ms == 'WT'):
            for pos, new_aa in parse_mutations(ms):
                if 0 <= pos < wt_len and (pos, new_aa) in idx_map:
                    cur[pos] = idx_map[(pos, new_aa)]
        rows[nz_idx:nz_idx + wt_len] = i
        cols[nz_idx:nz_idx + wt_len] = cur
        nz_idx += wt_len

    data = np.ones(nz_idx, dtype=np.float32)
    return sparse.csr_matrix((data, (rows[:nz_idx], cols[:nz_idx])),
                             shape=(n_rows, n_features), dtype=np.float32)


def select_top_k_interactions(df, top_k):
    counter = Counter()
    for ms in df['mutation_str']:
        muts = parse_mutations(ms)
        if len(muts) < 2:
            continue
        ps = sorted({p for p, _ in muts})
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                counter[(ps[i], ps[j])] += 1
    return [pair for pair, _ in counter.most_common(top_k)]


def build_interaction_sparse(df, top_pairs):
    """Binary pair indicator (row mutates BOTH p1 and p2 → 1)."""
    pair_to_idx = {pair: i for i, pair in enumerate(top_pairs)}
    rows, cols, data = [], [], []
    for i, ms in enumerate(df['mutation_str']):
        ps = sorted({p for p, _ in parse_mutations(ms)})
        if len(ps) < 2:
            continue
        for a in range(len(ps)):
            for b in range(a + 1, len(ps)):
                pair = (ps[a], ps[b])
                idx = pair_to_idx.get(pair)
                if idx is not None:
                    rows.append(i); cols.append(idx); data.append(1.0)
    return sparse.csr_matrix((data, (rows, cols)),
                             shape=(len(df), len(top_pairs)), dtype=np.float32)


@dataclass
class ParentArtifacts:
    parent: str
    wt_len: int
    wt_seq: str
    additive_idx_map: dict
    top_pairs: list
    ridge_add: Ridge
    ridge_epi: Ridge
    lgbm_model: lgb.LGBMRegressor
    n_rows: int


def fit_models(X_add, X_epi, y, rng):
    """Fit the 3 model classes. Returns (ridge_add, ridge_epi, lgbm)."""
    ridge_add = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True,
                      random_state=int(rng.integers(0, 2**31 - 1)))
    ridge_add.fit(X_add, y)

    ridge_epi = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True,
                      random_state=int(rng.integers(0, 2**31 - 1)))
    ridge_epi.fit(X_epi, y)

    lgbm_model = lgb.LGBMRegressor(
        random_state=int(rng.integers(0, 2**31 - 1)), **LGBM_PARAMS)
    lgbm_model.fit(X_add, y)
    return ridge_add, ridge_epi, lgbm_model


def predict_three(X_add, X_epi, ridge_add, ridge_epi, lgbm_model):
    """Return (additive_pred, epi_pred, lgbm_pred, mean_pred)."""
    p_add  = ridge_add.predict(X_add)
    p_epi  = ridge_epi.predict(X_epi)
    p_lgbm = lgbm_model.predict(X_add)
    p_mean = (p_add + p_epi + p_lgbm) / 3.0
    return p_add, p_epi, p_lgbm, p_mean


def train_parent_once(df_p, wt_seq, X_add_all, X_pair_all, X_epi_all, y_all, rng):
    """Fit on FULL parent data (no held-out)."""
    ridge_add, ridge_epi, lgbm_model = fit_models(X_add_all, X_epi_all, y_all, rng)
    return ParentArtifacts(
        parent=df_p['parent'].iloc[0],
        wt_len=len(wt_seq),
        wt_seq=wt_seq,
        additive_idx_map={},  # filled by caller
        top_pairs=[],          # filled by caller
        ridge_add=ridge_add,
        ridge_epi=ridge_epi,
        lgbm_model=lgbm_model,
        n_rows=len(df_p),
    )


def calibrate_lcb_fast(df_p, lcb_splits, X_add_all, X_epi_all, y_all, rng):
    """Refit per LCB fold (reuse precomputed X matrices for slicing)."""
    sp = lcb_splits.set_index('row_id')['fold'].to_dict()
    fold_per_row = np.array(
        [sp.get(rid, -1) for rid in df_p['row_id']], dtype=np.int64
    )

    cal = {}
    rows_list = []
    for bin_name in ('1', '2', '3', '4_5', '6_8'):
        fid = LCB_BIN_NAME_TO_INT[bin_name]
        held_mask = (fold_per_row == fid)
        train_mask = ~held_mask
        n_held = int(held_mask.sum())
        if n_held == 0:
            cal[bin_name] = {'q25': 0.0, 'q50': 0.0, 'q75': 0.0,
                             'n_held_out': 0, 'mae': float('nan'),
                             'spearman': float('nan')}
            continue

        train_idx = np.where(train_mask)[0]
        held_idx  = np.where(held_mask)[0]

        X_add_tr = X_add_all[train_idx]
        X_epi_tr = X_epi_all[train_idx]
        X_add_te = X_add_all[held_idx]
        X_epi_te = X_epi_all[held_idx]
        y_tr = y_all[train_idx]
        y_te = y_all[held_idx]

        ridge_add, ridge_epi, lgbm_model = fit_models(X_add_tr, X_epi_tr, y_tr, rng)
        p_add, p_epi, p_lgbm, p_mean = predict_three(
            X_add_te, X_epi_te, ridge_add, ridge_epi, lgbm_model
        )
        residuals = y_te - p_mean

        q25 = float(np.quantile(residuals, 0.25))
        q50 = float(np.quantile(residuals, 0.50))
        q75 = float(np.quantile(residuals, 0.75))
        mae = float(mean_absolute_error(y_te, p_mean))
        try:
            spr = float(stats.spearmanr(y_te, p_mean).statistic)
        except Exception:
            spr = float('nan')

        cal[bin_name] = {'q25': q25, 'q50': q50, 'q75': q75,
                         'n_held_out': n_held, 'mae': mae, 'spearman': spr}

        held_row_ids = df_p['row_id'].to_numpy()[held_idx]
        rows_list.append(pd.DataFrame({
            'row_id': held_row_ids,
            'bin_name': bin_name,
            'y_true': y_te,
            'pred_additive': p_add, 'pred_epistatic': p_epi,
            'pred_lgbm': p_lgbm, 'pred_mean': p_mean,
            'residual': residuals,
        }))

    residuals_df = pd.concat(rows_list, ignore_index=True) if rows_list else pd.DataFrame()
    return cal, residuals_df


def health_check_fast(df_p, X_add_all, X_epi_all, y_all,
                      artifacts, wt_brightness, leave_n_splits):
    """WT recovery (using artifacts.wt_seq) + per-n_muts leave_n_out gates."""
    out = {'parent': artifacts.parent}

    # WT recovery
    wt_df = pd.DataFrame({'mutation_str': ['WT']})
    X_add_wt = build_additive_sparse_full(wt_df, artifacts.wt_seq,
                                          artifacts.additive_idx_map)
    X_pair_wt = build_interaction_sparse(wt_df, artifacts.top_pairs)
    X_epi_wt = sparse.hstack([X_add_wt, X_pair_wt], format='csr')
    p_add  = float(artifacts.ridge_add.predict(X_add_wt)[0])
    p_epi  = float(artifacts.ridge_epi.predict(X_epi_wt)[0])
    p_lgbm = float(artifacts.lgbm_model.predict(X_add_wt)[0])
    p_mean = (p_add + p_epi + p_lgbm) / 3.0
    out['wt_recovery'] = {
        'wt_brightness': float(wt_brightness),
        'pred_additive': p_add, 'pred_epistatic': p_epi,
        'pred_lgbm': p_lgbm, 'pred_mean': p_mean,
        'abs_error': float(abs(p_mean - wt_brightness)),
        'within_0.1_log': bool(abs(p_mean - wt_brightness) <= WT_REC_TOL_LOG10),
    }

    # leave_n_out evaluation:
    # HONEST eval — refit per fold like LCB calibration. Held-out rows must
    # never be in the fit set, otherwise Spearman/MAE are training-set leakage.
    sp = leave_n_splits.set_index('row_id')['fold'].to_dict()
    fold_arr = np.array([sp.get(rid, -1) for rid in df_p['row_id']], dtype=np.int64)
    per_fold = {}
    for n in (1, 2, 3):
        held_mask = (fold_arr == n)
        if held_mask.sum() == 0:
            continue
        train_idx = np.where(~held_mask)[0]
        held_idx = np.where(held_mask)[0]

        X_add_tr = X_add_all[train_idx]; X_epi_tr = X_epi_all[train_idx]
        X_add_te = X_add_all[held_idx];  X_epi_te = X_epi_all[held_idx]
        y_tr = y_all[train_idx]
        y_te = y_all[held_idx]

        # Independent RNG per fold so refits are reproducible regardless of
        # which folds we iterate.
        fold_rng = np.random.default_rng(int(SEED_DEFAULT * 1000 + n))
        rg_add, rg_epi, lgbm_m = fit_models(X_add_tr, X_epi_tr, y_tr, fold_rng)
        p_add_h, p_epi_h, p_lgbm_h, p_mean_h = predict_three(
            X_add_te, X_epi_te, rg_add, rg_epi, lgbm_m
        )

        per_fold[f'n_muts_{n}'] = {
            'n_held_out': int(held_mask.sum()),
            'spearman_additive': float(stats.spearmanr(y_te, p_add_h).statistic),
            'spearman_ensemble': float(stats.spearmanr(y_te, p_mean_h).statistic),
            'mae_additive': float(mean_absolute_error(y_te, p_add_h)),
            'mae_ensemble': float(mean_absolute_error(y_te, p_mean_h)),
            'r2_ensemble': float(r2_score(y_te, p_mean_h)),
        }
    out['leave_n_out_eval'] = per_fold
    return out


def make_plots(parent, residuals_df, dest_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if residuals_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    bin_order = ['1', '2', '3', '4_5', '6_8']

    ax = axes[0]
    for b in bin_order:
        sub = residuals_df[residuals_df['bin_name'] == b]
        if len(sub):
            ax.scatter(sub['y_true'], sub['pred_mean'], s=2, alpha=0.3, label=f'bin {b} (n={len(sub)})')
    lo, hi = residuals_df['y_true'].min(), residuals_df['y_true'].max()
    ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
    ax.set_xlabel('y_true (log10 brightness)'); ax.set_ylabel('y_pred_ensemble')
    ax.set_title(f'{parent}: pred vs true (LCB held-out)')
    ax.legend(loc='lower right', fontsize=8, markerscale=2)

    ax = axes[1]
    data = [residuals_df[residuals_df['bin_name'] == b]['residual'].values for b in bin_order]
    ax.boxplot(data, tick_labels=[f'{b}\n(n={len(d)})' for b, d in zip(bin_order, data)],
               showfliers=False)
    ax.axhline(0, color='gray', lw=0.6, linestyle='--')
    ax.set_xlabel('n_muts bin'); ax.set_ylabel('residual')
    ax.set_title(f'{parent}: LCB residuals per bin')

    ax = axes[2]
    q25s = [np.quantile(residuals_df[residuals_df['bin_name'] == b]['residual'].values, 0.25)
            if len(residuals_df[residuals_df['bin_name'] == b]) else np.nan
            for b in bin_order]
    ax.bar(bin_order, q25s, color='#0279EE', alpha=0.85)
    for i, q in enumerate(q25s):
        ax.text(i, q, f'{q:.3f}', ha='center', va='top' if q < 0 else 'bottom', fontsize=9)
    ax.axhline(0, color='gray', lw=0.6, linestyle='--')
    ax.set_xlabel('n_muts bin'); ax.set_ylabel('q25(residual)')
    ax.set_title(f'{parent}: LCB q25 calibration')

    dest_png = Path(dest_png)
    dest_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest_png, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reconstructed', type=Path, required=True)
    ap.add_argument('--splits-dir', type=Path, required=True)
    ap.add_argument('--refs', type=Path, required=True)
    ap.add_argument('--out', dest='out_dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=SEED_DEFAULT)
    ap.add_argument('--top-k-interactions', type=int, default=TOP_K_INTERACTIONS)
    ap.add_argument('--manifest', type=Path, default=None)
    ap.add_argument('--parents', default=','.join(PARENTS))
    args = ap.parse_args()

    parents_run = [p.strip() for p in args.parents.split(',') if p.strip()]
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    wt_seqs = load_wt_sequences(args.refs)
    df = pd.read_parquet(args.reconstructed)
    if 'row_id' not in df.columns:
        df = df.reset_index(drop=True).reset_index().rename(columns={'index': 'row_id'})
    df['row_id'] = df['row_id'].astype(np.int64)

    wt_rows = df[df['mutation_str'] == 'WT']
    wt_brightness_map = wt_rows.set_index('parent')['log10_brightness'].to_dict()

    overall_health = {'parents': {}, 'seed': args.seed,
                      'top_k_interactions': args.top_k_interactions,
                      'lgbm_params': LGBM_PARAMS, 'ridge_alpha': RIDGE_ALPHA,
                      'feature_encoding': 'AA-at-every-position (v2 fix)'}
    artifact_shas = {}

    for parent in parents_run:
        if parent not in wt_seqs:
            print(f'ERROR: no WT for parent {parent} in refs', file=sys.stderr)
            return 2
        wt_seq = wt_seqs[parent]
        df_p = df[df['parent'] == parent].reset_index(drop=True).copy()
        if len(df_p) == 0:
            print(f'WARNING: no rows for {parent}', file=sys.stderr); continue

        print(f'\n=== {parent} (n={len(df_p)}, wt_len={len(wt_seq)}) ===')
        t_parent = time.time()
        rng = np.random.default_rng(args.seed)

        # Build features ONCE
        t_feat = time.time()
        n_feat, idx_map = additive_feature_index(len(wt_seq))
        X_add_all = build_additive_sparse_full(df_p, wt_seq, idx_map)
        top_pairs = select_top_k_interactions(df_p, args.top_k_interactions)
        X_pair_all = build_interaction_sparse(df_p, top_pairs)
        X_epi_all = sparse.hstack([X_add_all, X_pair_all], format='csr')
        y_all = df_p['log10_brightness'].to_numpy()
        print(f'  features built in {time.time() - t_feat:.1f}s'
              f' (X_add: {X_add_all.shape}, nnz={X_add_all.nnz}; '
              f'X_epi: {X_epi_all.shape})')

        # Fit FULL artifacts
        t_train = time.time()
        artifacts = train_parent_once(df_p, wt_seq, X_add_all,
                                      X_pair_all, X_epi_all, y_all, rng)
        artifacts.additive_idx_map = idx_map
        artifacts.top_pairs = top_pairs
        print(f'  trained 3 models on full data in {time.time() - t_train:.1f}s')

        # LCB calibration
        t_cal = time.time()
        lcb_split = pd.read_parquet(
            args.splits_dir / f'{parent}_leave_count_bin_out.parquet'
        )
        cal, residuals_df = calibrate_lcb_fast(
            df_p, lcb_split, X_add_all, X_epi_all, y_all, rng
        )
        print(f'  LCB calibration done in {time.time() - t_cal:.1f}s'
              f' (held-out total: {len(residuals_df)})')

        # Health
        wt_br = float(wt_brightness_map.get(parent, float('nan')))
        leave_n = pd.read_parquet(args.splits_dir / f'{parent}_leave_n_out.parquet')
        health = health_check_fast(df_p, X_add_all, X_epi_all, y_all,
                                   artifacts, wt_br, leave_n)

        # Persist
        pdir = args.out_dir / parent
        write_joblib_safe(artifacts.ridge_add, pdir / 'ridge_additive.joblib')
        write_joblib_safe(artifacts.ridge_epi, pdir / 'ridge_epistatic.joblib')
        write_joblib_safe(artifacts.lgbm_model, pdir / 'lgbm.joblib')

        write_json_safe({
            'parent': parent, 'wt_len': artifacts.wt_len,
            'wt_seq': wt_seq,
            'aa_alphabet': AA_ALPHABET,
            'top_k_interactions': args.top_k_interactions,
            'top_pairs_0based': artifacts.top_pairs,
            'n_train_rows': artifacts.n_rows, 'seed': args.seed,
            'lgbm_params': LGBM_PARAMS, 'ridge_alpha': RIDGE_ALPHA,
            'feature_encoding': 'AA-at-every-position (v2)',
        }, pdir / 'feature_meta.json')

        write_json_safe({
            'parent': parent, 'n_muts_scope': '[1, 8]',
            'bin_definitions': LCB_BIN_RANGES,
            'wt_brightness_log10': wt_br,
            'safety_threshold_log10': wt_br + float(np.log10(0.30)),
            'calibration': cal,
            'note_round9': (
                'q25 valid only for n_muts in [1, 8]; '
                'n_muts >= 9 candidates rejected at generation (hard cap)'
            ),
        }, pdir / 'lcb_calibration.json')

        if not residuals_df.empty:
            write_csv_safe(residuals_df, pdir / 'lcb_residuals.csv')
        make_plots(parent, residuals_df, pdir / 'health_check_plots.png')

        health_md = [
            f'# {parent} brightness model health check (v2: AA-at-every-position)\n',
            f'**Trained on**: {artifacts.n_rows} rows (WT len {artifacts.wt_len})',
            f'**Seed**: {args.seed}',
            f'**Features**: {artifacts.wt_len * len(AA_ALPHABET)} additive '
            f'+ {len(artifacts.top_pairs)} pairwise',
            f'**Models**: Ridge (additive, α={RIDGE_ALPHA}), '
            f'Ridge (epistatic, α={RIDGE_ALPHA}), LightGBM',
            f'**Wall time**: {time.time() - t_parent:.1f}s\n',
            '## (b) WT recovery',
            f'- WT log10 brightness (data): **{health["wt_recovery"]["wt_brightness"]:.4f}**',
            f'- Predicted (additive): {health["wt_recovery"]["pred_additive"]:.4f}',
            f'- Predicted (epistatic): {health["wt_recovery"]["pred_epistatic"]:.4f}',
            f'- Predicted (LightGBM): {health["wt_recovery"]["pred_lgbm"]:.4f}',
            f'- Predicted (mean ensemble): **{health["wt_recovery"]["pred_mean"]:.4f}**',
            f'- |error| = {health["wt_recovery"]["abs_error"]:.4f} log; '
            f'within ±{WT_REC_TOL_LOG10}: **{health["wt_recovery"]["within_0.1_log"]}**\n',
            '## (c) Ensemble vs additive on leave_n_out',
            '| n_muts | n_held | Spearman (add) | Spearman (ens) | MAE (add) | MAE (ens) | R² (ens) |',
            '|--------|-------:|---------------:|---------------:|----------:|----------:|---------:|',
        ]
        for k, v in health.get('leave_n_out_eval', {}).items():
            health_md.append(
                f'| {k} | {v["n_held_out"]} | {v["spearman_additive"]:.4f} | '
                f'{v["spearman_ensemble"]:.4f} | {v["mae_additive"]:.4f} | '
                f'{v["mae_ensemble"]:.4f} | {v["r2_ensemble"]:.4f} |'
            )
        health_md.append('\n## (d) LCB calibration (n_muts ∈ [1, 8])')
        health_md.append('| bin | n_held | q25 | q50 | q75 | MAE | Spearman |')
        health_md.append('|-----|-------:|----:|----:|----:|----:|---------:|')
        for b, v in cal.items():
            health_md.append(
                f'| {b} | {v["n_held_out"]} | {v["q25"]:.4f} | {v["q50"]:.4f} | '
                f'{v["q75"]:.4f} | {v["mae"]:.4f} | {v["spearman"]:.4f} |'
            )
        write_text_safe('\n'.join(health_md) + '\n', pdir / 'health_check_report.md')

        overall_health['parents'][parent] = health
        overall_health['parents'][parent]['lcb_calibration'] = cal
        print(f'  total: {time.time() - t_parent:.1f}s')

        for fn in ('ridge_additive.joblib', 'ridge_epistatic.joblib',
                   'lgbm.joblib', 'feature_meta.json', 'lcb_calibration.json',
                   'health_check_report.md', 'health_check_plots.png'):
            path = pdir / fn
            if path.exists():
                artifact_shas[f'models/{parent}/{fn}'] = sha256(path)

    summary_rows = []
    for parent, h in overall_health['parents'].items():
        wt = h['wt_recovery']
        row = {
            'parent': parent,
            'wt_true': wt['wt_brightness'],
            'wt_pred_mean': wt['pred_mean'],
            'wt_abs_err': wt['abs_error'],
            'wt_within_0.1_log': wt['within_0.1_log'],
        }
        for b in ('1', '2', '3', '4_5', '6_8'):
            if b in h['lcb_calibration']:
                row[f'lcb_q25_{b}'] = h['lcb_calibration'][b]['q25']
                row[f'lcb_mae_{b}'] = h['lcb_calibration'][b]['mae']
        summary_rows.append(row)
    if summary_rows:
        write_csv_safe(pd.DataFrame(summary_rows),
                       args.out_dir / 'health_summary.csv')
    write_json_safe(overall_health, args.out_dir / 'health_summary.json')

    wall = time.time() - t0
    ended = datetime.now(timezone.utc).isoformat()
    if args.manifest:
        entry = {
            'script': '03_train_brightness_models.py',
            'started': started, 'ended': ended, 'wall_seconds': round(wall, 2),
            'cmd': ' '.join(sys.argv), 'exit_code': 0, 'seed': args.seed,
            'parents': parents_run,
            'top_k_interactions': args.top_k_interactions,
            'lgbm_params': LGBM_PARAMS, 'ridge_alpha': RIDGE_ALPHA,
            'feature_encoding': 'AA-at-every-position (v2)',
            'artifact_sha256': artifact_shas,
        }
        update_manifest_safe(args.manifest, entry)

    print(f'\nAll parents trained in {wall:.1f}s. Models in {args.out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
