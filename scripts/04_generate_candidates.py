#!/usr/bin/env python3
"""
04_generate_candidates.py — candidate enumeration and brightness gate.

Implements seed pools, enumeration rules, hard caps and the calibrated-LCB
brightness gate. Sequence and structure scoring is handled by the package.

Two modes:
  --mode dms     — DMS lane: avGFP / amacGFP / cgreGFP / ppluGFP. n_muts ≤ 8.
                   Generates anchor_pool (training-set rows passing safety line
                   and not excluded) + novel_pool (combinatorial seeds from
                   Source A + Source B). Applies Stage A LCB gate.
  --mode sf_ood  — sfGFP lane: novel_pool only, n_muts ∈ {1,2,3}, no LCB gate
                   (sfGFP is treated as out of distribution).

Outputs per-parent parquet:
  work/candidates/<parent>.parquet

Columns (canonical, all parquets share):
  parent           str
  candidate_id     str       (deterministic: <parent>_<source>_<sha8>)
  source_pool      str       one of {anchor, novel}
  seed_source      str       comma-joined subset of {data, literature, structure}
  sequence         str       full amino-acid sequence (parent WT + mutations)
  mutation_set     str       canonical sorted "P{pos+1}{new_aa}" string
  mutation_set_0based str    canonical sorted "{pos}:{new_aa}" string for downstream
  n_muts           int64
  in_exclusion_list bool
  in_training_set  bool
  measured_log10_brightness float (anchor_pool only; NaN otherwise)
  pred_additive    float
  pred_epistatic   float
  pred_lgbm        float
  pred_mean        float
  calibrated_LCB   float
  lcb_q25_used     float
  lcb_bin_name     str
  passes_stage_a   bool
  reject_reason    str       empty if passes; otherwise one of {excluded, no_change,
                             length_outside_220_250, stop_or_invalid_aa, lcb_below_safety,
                             nmuts_above_cap, sfgfp_forbidden_position, not_start_with_M}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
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
from scipy import sparse

import joblib

# ---------------------------------------------------------------------------
# Constants (locked, must match 03_train_brightness_models.py)
# ---------------------------------------------------------------------------

AA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY*'
AA_STANDARD = set('ACDEFGHIKLMNPQRSTVWY')  # 20 standard AAs; submission excludes *
DMS_PARENTS = ('avGFP', 'amacGFP', 'cgreGFP', 'ppluGFP')

# Hard caps
DMS_NMUT_CAP = 8
SF_NMUT_CAP = 3

# LCB bins
LCB_BIN_RANGES = {'1': (1, 1), '2': (2, 2), '3': (3, 3),
                  '4_5': (4, 5), '6_8': (6, 8)}

# 30%-of-WT log10 safety line: WT_log10 + log10(0.30) = WT_log10 - 0.5229
SAFETY_LINE_DELTA = float(np.log10(0.30))   # -0.5228787...

# sfGFP forbidden positions (0-based)
SF_FORBIDDEN_POS_0BASED = {29, 38, 64, 79, 98, 104, 144, 152, 162, 170, 205}

# Submission constraints
SUBMISSION_MIN_LEN = 220
SUBMISSION_MAX_LEN = 250

# Source-A threshold (Δbrightness ≥ 0.05 vs WT)
SOURCE_A_DELTA = 0.05

# Source-B literature pool
LITERATURE_POOL_AVGFP_0BASED = [
    ('S30R', 29, 'R', 'Pedelacq2006_sfGFP_set1'),
    ('Y39N', 38, 'N', 'Pedelacq2006_sfGFP_set1'),
    ('F64L', 63, 'L', 'Pedelacq2006_sfGFP_set1'),
    ('S65T', 64, 'T', 'Pedelacq2006_sfGFP_set1'),
    ('F99S', 98, 'S', 'Pedelacq2006_sfGFP_set1'),
    ('N105T', 104, 'T', 'Pedelacq2006_sfGFP_set1'),
    ('Y145F', 144, 'F', 'Pedelacq2006_sfGFP_set1'),
    ('M153T', 152, 'T', 'Pedelacq2006_sfGFP_set1'),
    ('V163A', 162, 'A', 'Pedelacq2006_sfGFP_set1'),
    ('I171V', 170, 'V', 'Pedelacq2006_sfGFP_set1'),
    ('A206V', 205, 'V', 'Pedelacq2006_sfGFP_set1'),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _stage_then_copy(write_fn, dest_path, suffix):
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    write_fn(dest_path)


def write_parquet_safe(df, dest):
    _stage_then_copy(lambda p: df.to_parquet(p, index=False), dest, '.parquet')


def write_json_safe(obj, dest):
    def w(p):
        with open(p, 'w') as f:
            json.dump(obj, f, indent=2)
    _stage_then_copy(w, dest, '.json')


def write_csv_safe(df, dest):
    _stage_then_copy(lambda p: df.to_csv(p, index=False), dest, '.csv')


# ---------------------------------------------------------------------------
# Mutation utilities
# ---------------------------------------------------------------------------

_MUT_RE = re.compile(r'^([ACDEFGHIKLMNPQRSTVWY*])(\d+)([ACDEFGHIKLMNPQRSTVWY*])$')


def parse_mutations(s):
    """Parse 'X1Y:X2Y:...' to [(pos_0based, new_aa)]."""
    if s is None:
        return []
    if isinstance(s, float) and np.isnan(s):
        return []
    s = str(s).strip()
    if s == '' or s.upper() == 'WT':
        return []
    parts = re.split(r'[:\s,;]+', s)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        m = _MUT_RE.match(p)
        if not m:
            continue
        old, pos_label, new = m.group(1), int(m.group(2)), m.group(3)
        # NOTE: DMS mutation_str position labels are already 0-based refs.fasta positions
        # (verified by direct sequence comparison; see test_dms_label_is_0based_in_refs).
        # 03_train_brightness_models.py uses positions as-is, so we must match that here.
        pos = pos_label
        if old != new:
            out.append((pos, new))
    return out


def apply_mutations(wt_seq, muts_0based):
    """Apply [(pos_0based, new_aa), ...] to wt_seq; returns mutated str."""
    arr = list(wt_seq)
    for pos, aa in muts_0based:
        if 0 <= pos < len(arr):
            arr[pos] = aa
    return ''.join(arr)


def canonical_mut_str_1based(muts_0based, wt_seq):
    if not muts_0based:
        return ''
    items = sorted({(pos, new) for pos, new in muts_0based if 0 <= pos < len(wt_seq)})
    # NOTE: format like 'X<pos>Y' where <pos> is the 0-based refs.fasta position.
    # This matches the DMS dataset's mutation_str convention.
    return ':'.join(f'{wt_seq[pos]}{pos}{new}' for pos, new in items)


def canonical_mut_str_0based(muts_0based):
    if not muts_0based:
        return ''
    items = sorted({(pos, new) for pos, new in muts_0based})
    return ':'.join(f'{pos}:{new}' for pos, new in items)


def candidate_id(parent, source, mutation_str_0based, sequence):
    h = hashlib.sha1(f'{parent}|{source}|{sequence}'.encode()).hexdigest()[:10]
    return f'{parent}_{source}_{h}'


# ---------------------------------------------------------------------------
# Feature builders (must MATCH 03_train_brightness_models.py v2)
# ---------------------------------------------------------------------------

def additive_feature_index(wt_len):
    idx = {}
    n = 0
    for pos in range(wt_len):
        for aa in AA_ALPHABET:
            idx[(pos, aa)] = n
            n += 1
    return n, idx


def build_additive_sparse_full(sequences, wt_seq, idx_map):
    """Encode AA at EVERY position (wt_len nnz per row) from full sequences."""
    wt_len = len(wt_seq)
    n_features = wt_len * len(AA_ALPHABET)
    seqs = list(sequences)
    n_rows = len(seqs)
    rows = np.empty(n_rows * wt_len, dtype=np.int32)
    cols = np.empty(n_rows * wt_len, dtype=np.int32)
    wt_template = np.array([idx_map[(p, wt_seq[p])] for p in range(wt_len)], dtype=np.int32)
    nz_idx = 0
    for i, seq in enumerate(seqs):
        cur = wt_template.copy()
        if len(seq) == wt_len:
            for p in range(wt_len):
                aa = seq[p]
                key = (p, aa)
                if key in idx_map:
                    cur[p] = idx_map[key]
        rows[nz_idx:nz_idx + wt_len] = i
        cols[nz_idx:nz_idx + wt_len] = cur
        nz_idx += wt_len
    data = np.ones(nz_idx, dtype=np.float32)
    return sparse.csr_matrix((data, (rows[:nz_idx], cols[:nz_idx])),
                             shape=(n_rows, n_features), dtype=np.float32)


def build_interaction_sparse(mutation_lists_0based, top_pairs):
    if not top_pairs:
        return sparse.csr_matrix((len(mutation_lists_0based), 0), dtype=np.float32)
    pair_idx = {(p1, p2): i for i, (p1, p2) in enumerate(top_pairs)}
    n_rows = len(mutation_lists_0based)
    rows, cols = [], []
    for i, muts in enumerate(mutation_lists_0based):
        if not muts:
            continue
        positions = sorted({p for p, _ in muts})
        for j in range(len(positions)):
            for k in range(j + 1, len(positions)):
                p1, p2 = positions[j], positions[k]
                if (p1, p2) in pair_idx:
                    rows.append(i); cols.append(pair_idx[(p1, p2)])
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)),
                             shape=(n_rows, len(top_pairs)), dtype=np.float32)


# ---------------------------------------------------------------------------
# Seed pool construction
# ---------------------------------------------------------------------------

def build_source_a_pool(recon_singles_p, wt_brightness, exclusion_set,
                        delta_threshold=SOURCE_A_DELTA):
    sub = recon_singles_p[
        recon_singles_p['log10_brightness'] >= wt_brightness + delta_threshold
    ].copy()
    rows = []
    for _, r in sub.iterrows():
        muts = parse_mutations(r['mutation_str'])
        if len(muts) != 1:
            continue
        pos, aa = muts[0]
        rows.append({
            'pos_0based': pos, 'new_aa': aa,
            'measured_log10_brightness': float(r['log10_brightness']),
            'sequence': r['sequence'],
            'delta_log10_vs_wt': float(r['log10_brightness']) - wt_brightness,
            'in_exclusion_list': r['sequence'] in exclusion_set,
        })
    return pd.DataFrame(rows)


def build_source_b_pool(parent, wt_seq):
    """Source B — literature/structure-curated mutations, conservatively
    transferred only when the parent has the SAME WT residue at the position."""
    rows = []
    for label, pos, new, ev in LITERATURE_POOL_AVGFP_0BASED:
        if pos < 0 or pos >= len(wt_seq):
            continue
        src_aa = label[0]
        if wt_seq[pos] != src_aa:
            continue
        if wt_seq[pos] == new:
            continue
        rows.append({
            'pos_0based': pos, 'new_aa': new,
            'evidence': ev, 'tier': 'literature_conservative_aligned',
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Candidate generation (per parent)
# ---------------------------------------------------------------------------

def generate_anchor_candidates(recon_p, wt_brightness, exclusion_set, parent,
                               safety_threshold):
    rows = []
    for _, r in recon_p.iterrows():
        if r['n_muts'] < 1 or r['n_muts'] > DMS_NMUT_CAP:
            continue
        # Skip stop-loss extensions: the 04 feature pipeline silently falls back to
        # WT features for sequences of unexpected length, so predictions for these
        # would be meaningless. Drop them rather than emit invalid candidates.
        if r.get('has_stop_extension', False):
            continue
        seq = r['sequence']
        if not (SUBMISSION_MIN_LEN <= len(seq) <= SUBMISSION_MAX_LEN):
            continue
        if any(c not in AA_STANDARD for c in seq):
            continue
        if r['log10_brightness'] < safety_threshold:
            continue
        if seq in exclusion_set:
            continue
        rows.append({
            'sequence': seq,
            'mutation_str_input': r['mutation_str'],
            'measured_log10_brightness': float(r['log10_brightness']),
            'n_muts': int(r['n_muts']),
        })
    return pd.DataFrame(rows)



def sample_novel_combinations(source_a, source_b, wt_seq, n_muts_dist,
                              max_candidates, exclusion_set, training_seq_set,
                              parent, rng, forbid_positions=None):
    forbid_positions = set(forbid_positions or [])
    seeds = []
    for _, r in source_a.iterrows():
        if r['pos_0based'] in forbid_positions:
            continue
        seeds.append({'pos': int(r['pos_0based']), 'aa': r['new_aa'], 'source': 'data'})
    for _, r in source_b.iterrows():
        if r['pos_0based'] in forbid_positions:
            continue
        dup = any(s['pos'] == int(r['pos_0based']) and s['aa'] == r['new_aa']
                  for s in seeds)
        if not dup:
            seeds.append({'pos': int(r['pos_0based']), 'aa': r['new_aa'],
                          'source': 'literature'})
    if not seeds:
        return []

    candidates = []
    seen_sequences = set()
    seeds_by_pos = {}
    for s in seeds:
        seeds_by_pos.setdefault(s['pos'], []).append(s)
    positions = sorted(seeds_by_pos.keys())

    target_per_nmuts = {n: int(round(frac * max_candidates))
                        for n, frac in n_muts_dist.items()}

    for n_target, target in target_per_nmuts.items():
        if target <= 0:
            continue
        if n_target == 1:
            for pos in positions:
                for s in seeds_by_pos[pos]:
                    seq = apply_mutations(wt_seq, [(s['pos'], s['aa'])])
                    if seq == wt_seq:
                        continue
                    if seq in seen_sequences:
                        continue
                    seen_sequences.add(seq)
                    candidates.append({
                        'sequence': seq,
                        'mutation_set_0based': [(s['pos'], s['aa'])],
                        'n_muts': 1, 'seed_source': s['source'],
                    })
            continue
        if len(positions) < n_target:
            continue
        attempts = 0
        max_attempts = target * 8 + 50
        candidate_set_local = set()
        while len(candidate_set_local) < target and attempts < max_attempts:
            attempts += 1
            chosen_positions = rng.choice(len(positions), size=n_target, replace=False)
            seed_subset = []
            sources = set()
            for pi in chosen_positions:
                pool_at_pos = seeds_by_pos[positions[pi]]
                if len(pool_at_pos) == 1:
                    chosen = pool_at_pos[0]
                else:
                    chosen = pool_at_pos[int(rng.integers(0, len(pool_at_pos)))]
                seed_subset.append((chosen['pos'], chosen['aa']))
                sources.add(chosen['source'])
            mset_key = tuple(sorted(seed_subset))
            if mset_key in candidate_set_local:
                continue
            seq = apply_mutations(wt_seq, list(seed_subset))
            if seq == wt_seq:
                continue
            if not (SUBMISSION_MIN_LEN <= len(seq) <= SUBMISSION_MAX_LEN):
                continue
            if any(c not in AA_STANDARD for c in seq):
                continue
            if seq in seen_sequences:
                continue
            candidate_set_local.add(mset_key)
            seen_sequences.add(seq)
            candidates.append({
                'sequence': seq,
                'mutation_set_0based': list(seed_subset),
                'n_muts': n_target,
                'seed_source': ','.join(sorted(sources)),
            })

    for c in candidates:
        c['in_exclusion_list'] = c['sequence'] in exclusion_set
        c['in_training_set'] = c['sequence'] in training_seq_set
    return candidates


# ---------------------------------------------------------------------------
# Stage A brightness gate (calibrated LCB)
# ---------------------------------------------------------------------------

def nmuts_to_bin(n_muts):
    for bin_name, (lo, hi) in LCB_BIN_RANGES.items():
        if lo <= n_muts <= hi:
            return bin_name
    return None


def stage_a_score(sequences, mutation_sets, wt_seq, lcb_calibration,
                  feature_meta, ridge_add, ridge_epi, lgbm_model):
    wt_len = len(wt_seq)
    n_feat_add, idx_map = additive_feature_index(wt_len)
    X_add = build_additive_sparse_full(sequences, wt_seq, idx_map)
    top_pairs = [tuple(pair) for pair in feature_meta['top_pairs_0based']]
    X_pair = build_interaction_sparse(mutation_sets, top_pairs)
    X_epi = sparse.hstack([X_add, X_pair], format='csr')

    p_add = ridge_add.predict(X_add)
    p_epi = ridge_epi.predict(X_epi)
    p_lgbm = lgbm_model.predict(X_add)
    p_mean = (p_add + p_epi + p_lgbm) / 3.0

    n_muts_arr = np.array([len(m) for m in mutation_sets], dtype=np.int64)
    q25_used = np.zeros_like(p_mean)
    bin_names = []
    for i, n in enumerate(n_muts_arr):
        bn = nmuts_to_bin(int(n))
        if bn is None:
            q25_used[i] = 0.0
            bin_names.append('')
            continue
        cal = lcb_calibration[bn]
        q = float(cal['q25'])
        if q > 0:
            q = 0.0
        q25_used[i] = q
        bin_names.append(bn)
    calibrated_lcb = p_mean + q25_used
    return {
        'pred_additive': p_add, 'pred_epistatic': p_epi,
        'pred_lgbm': p_lgbm, 'pred_mean': p_mean,
        'calibrated_LCB': calibrated_lcb, 'lcb_q25_used': q25_used,
        'lcb_bin_name': np.array(bin_names),
    }


# ---------------------------------------------------------------------------
# Main per-parent driver
# ---------------------------------------------------------------------------

def load_models_for_parent(models_dir, parent):
    pdir = Path(models_dir) / parent
    ridge_add = joblib.load(pdir / 'ridge_additive.joblib')
    ridge_epi = joblib.load(pdir / 'ridge_epistatic.joblib')
    lgbm_model = joblib.load(pdir / 'lgbm.joblib')
    with open(pdir / 'feature_meta.json') as f:
        feature_meta = json.load(f)
    with open(pdir / 'lcb_calibration.json') as f:
        lcb_artifact = json.load(f)
    return ridge_add, ridge_epi, lgbm_model, feature_meta, lcb_artifact


def parse_nmuts_dist(s):
    out = {}
    for part in s.split(','):
        if ':' not in part:
            continue
        k, v = part.split(':')
        out[int(k)] = float(v)
    return out


def run_dms_parent(parent, args, recon, wt_seqs, exclusion_set, training_seq_sets, rng):
    t_parent = time.time()
    print(f'\n=== {parent} (mode=dms) ===', flush=True)

    wt_seq = wt_seqs[parent]
    recon_p = recon[recon['parent'] == parent].reset_index(drop=True).copy()
    wt_brightness = float(recon_p[recon_p['mutation_str'] == 'WT'].iloc[0]['log10_brightness'])
    safety_threshold = wt_brightness + SAFETY_LINE_DELTA

    ridge_add, ridge_epi, lgbm_model, feature_meta, lcb_artifact = \
        load_models_for_parent(args.models_dir, parent)
    lcb_calibration = lcb_artifact['calibration']
    print(f'  WT brightness: {wt_brightness:.4f}; safety threshold: {safety_threshold:.4f}', flush=True)

    recon_singles_p = recon_p[recon_p['n_muts'] == 1]
    source_a = build_source_a_pool(recon_singles_p, wt_brightness, exclusion_set)
    print(f'  Source A (data-driven beneficial singles): {len(source_a)} candidates', flush=True)

    source_b = build_source_b_pool(parent, wt_seq)
    print(f'  Source B (literature aligned): {len(source_b)} candidates', flush=True)

    anchor_df = generate_anchor_candidates(recon_p, wt_brightness, exclusion_set,
                                            parent, safety_threshold)
    print(f'  Anchor pool (passes safety + excluded + length + valid AA): {len(anchor_df)}', flush=True)

    n_muts_dist = parse_nmuts_dist(args.n_muts_dist)
    novel = sample_novel_combinations(
        source_a, source_b, wt_seq, n_muts_dist, args.max_candidates,
        exclusion_set, training_seq_sets[parent], parent, rng,
        forbid_positions=set(),
    )
    print(f'  Novel pool (combinatorial draws): {len(novel)}', flush=True)

    rows = []
    for _, a in anchor_df.iterrows():
        muts = parse_mutations(a['mutation_str_input'])
        rows.append({
            'parent': parent, 'source_pool': 'anchor', 'seed_source': 'data',
            'sequence': a['sequence'],
            'mutation_set_0based_list': muts,
            'n_muts': int(a['n_muts']),
            'measured_log10_brightness': float(a['measured_log10_brightness']),
            'in_training_set': True, 'in_exclusion_list': False,
        })
    for c in novel:
        rows.append({
            'parent': parent, 'source_pool': 'novel',
            'seed_source': c['seed_source'],
            'sequence': c['sequence'],
            'mutation_set_0based_list': c['mutation_set_0based'],
            'n_muts': int(c['n_muts']),
            'measured_log10_brightness': float('nan'),
            'in_training_set': bool(c['in_training_set']),
            'in_exclusion_list': bool(c['in_exclusion_list']),
        })

    cand_df = pd.DataFrame(rows)
    if cand_df.empty:
        print(f'  WARNING: no candidates for {parent}', flush=True)
        return cand_df, {'parent': parent, 'mode': 'dms',
                          'wt_brightness': wt_brightness,
                          'safety_threshold': safety_threshold,
                          'counts': {}, 'wall_time_seconds': time.time() - t_parent}

    cand_df = cand_df.sort_values(['parent', 'sequence', 'source_pool'],
                                   ascending=[True, True, True])
    cand_df = cand_df.drop_duplicates(subset=['parent', 'sequence'], keep='first').reset_index(drop=True)

    counts = {'after_dedup': len(cand_df)}
    print(f'  After dedup: {len(cand_df)} candidates', flush=True)

    print(f'  Scoring Stage A on {len(cand_df)} candidates...', flush=True)
    t_score = time.time()
    scores = stage_a_score(
        cand_df['sequence'].tolist(),
        cand_df['mutation_set_0based_list'].tolist(),
        wt_seq, lcb_calibration, feature_meta,
        ridge_add, ridge_epi, lgbm_model,
    )
    for k, v in scores.items():
        cand_df[k] = v
    print(f'  Stage A scored in {time.time() - t_score:.1f}s', flush=True)

    cand_df['reject_reason'] = ''
    cand_df['passes_stage_a'] = False
    for i in cand_df.index:
        seq = cand_df.at[i, 'sequence']
        n_muts = int(cand_df.at[i, 'n_muts'])
        lcb = float(cand_df.at[i, 'calibrated_LCB'])
        if cand_df.at[i, 'in_exclusion_list']:
            cand_df.at[i, 'reject_reason'] = 'excluded'; continue
        if n_muts > DMS_NMUT_CAP:
            cand_df.at[i, 'reject_reason'] = 'nmuts_above_cap'; continue
        if n_muts < 1:
            cand_df.at[i, 'reject_reason'] = 'no_change'; continue
        if not (SUBMISSION_MIN_LEN <= len(seq) <= SUBMISSION_MAX_LEN):
            cand_df.at[i, 'reject_reason'] = 'length_outside_220_250'; continue
        if any(c not in AA_STANDARD for c in seq):
            cand_df.at[i, 'reject_reason'] = 'stop_or_invalid_aa'; continue
        if not seq.startswith('M'):
            cand_df.at[i, 'reject_reason'] = 'not_start_with_M'; continue
        if lcb < safety_threshold:
            cand_df.at[i, 'reject_reason'] = 'lcb_below_safety'; continue
        cand_df.at[i, 'passes_stage_a'] = True

    for reason in ('excluded', 'nmuts_above_cap', 'length_outside_220_250',
                    'stop_or_invalid_aa', 'not_start_with_M', 'lcb_below_safety'):
        counts[reason] = int((cand_df['reject_reason'] == reason).sum())
    counts['passes_stage_a'] = int(cand_df['passes_stage_a'].sum())

    pass_df = cand_df[cand_df['passes_stage_a']]
    counts['passes_stage_a_anchor'] = int((pass_df['source_pool'] == 'anchor').sum())
    counts['passes_stage_a_novel'] = int((pass_df['source_pool'] == 'novel').sum())

    print(f'  Stage A pass: {counts["passes_stage_a"]} '
          f'(anchor={counts["passes_stage_a_anchor"]}, novel={counts["passes_stage_a_novel"]})', flush=True)

    cand_df['mutation_set_0based'] = cand_df['mutation_set_0based_list'].apply(canonical_mut_str_0based)
    cand_df['mutation_set'] = cand_df['mutation_set_0based_list'].apply(
        lambda ms: canonical_mut_str_1based(ms, wt_seq)
    )
    cand_df['candidate_id'] = [
        candidate_id(parent, row['source_pool'], row['mutation_set_0based'],
                     row['sequence'])
        for _, row in cand_df.iterrows()
    ]

    final_cols = [
        'parent', 'candidate_id', 'source_pool', 'seed_source', 'sequence',
        'mutation_set', 'mutation_set_0based', 'n_muts',
        'in_exclusion_list', 'in_training_set',
        'measured_log10_brightness',
        'pred_additive', 'pred_epistatic', 'pred_lgbm', 'pred_mean',
        'calibrated_LCB', 'lcb_q25_used', 'lcb_bin_name',
        'passes_stage_a', 'reject_reason',
    ]
    cand_df = cand_df[final_cols].copy()

    summary = {
        'parent': parent, 'mode': 'dms',
        'wt_brightness': wt_brightness,
        'safety_threshold': safety_threshold,
        'source_a_size': len(source_a),
        'source_b_size': len(source_b),
        'anchor_pool_size': len(anchor_df),
        'novel_pool_size': len(novel),
        'counts': counts,
        'n_muts_dist': n_muts_dist,
        'wall_time_seconds': time.time() - t_parent,
    }
    print(f'  total: {time.time() - t_parent:.1f}s', flush=True)
    return cand_df, summary


def run_sfgfp_ood(args, recon, wt_seqs, exclusion_set, training_seq_sets, rng):
    t_parent = time.time()
    parent = 'sfGFP'
    print(f'\n=== {parent} (mode=sf_ood) ===', flush=True)

    if parent not in wt_seqs:
        return pd.DataFrame(), {'parent': parent, 'mode': 'sf_ood',
                                 'error': 'no_sfgfp_ref'}

    wt_seq = wt_seqs[parent]
    n_muts_dist = parse_nmuts_dist(args.n_muts_dist)
    print(f'  sfGFP WT length: {len(wt_seq)}; n_muts dist: {n_muts_dist}', flush=True)

    av_brightness = float(recon[(recon['parent'] == 'avGFP')
                                & (recon['mutation_str'] == 'WT')].iloc[0]['log10_brightness'])
    av_singles = recon[(recon['parent'] == 'avGFP') & (recon['n_muts'] == 1)]
    source_a_seeds = []
    for _, r in av_singles.iterrows():
        if r['log10_brightness'] < av_brightness + SOURCE_A_DELTA:
            continue
        muts = parse_mutations(r['mutation_str'])
        if len(muts) != 1:
            continue
        pos, aa = muts[0]
        if not (0 <= pos < len(wt_seq)):
            continue
        if pos in SF_FORBIDDEN_POS_0BASED:
            continue
        # NOTE: We cannot trust mutation_str's src letter (the DMS dataset's labeling does NOT
        # match avGFP WT — verified by inspection in candidate). Instead, use refs.fasta as ground truth:
        # only graft this avGFP mutation into sfGFP if avGFP and sfGFP have the SAME WT residue at
        # the position (so the mutation is the same residue change in both backgrounds).
        av_wt_seq = wt_seqs.get('avGFP', '')
        if not av_wt_seq or pos >= len(av_wt_seq):
            continue
        if av_wt_seq[pos] != wt_seq[pos]:
            # sfGFP has a different WT residue at this position; cannot graft directly
            continue
        if wt_seq[pos] == aa:
            continue
        source_a_seeds.append({'pos': pos, 'aa': aa, 'source': 'data'})

    source_b_seeds = []
    for label, pos, new, ev in LITERATURE_POOL_AVGFP_0BASED:
        if pos in SF_FORBIDDEN_POS_0BASED:
            continue
        if pos < 0 or pos >= len(wt_seq):
            continue
        if wt_seq[pos] != label[0]:
            continue
        if wt_seq[pos] == new:
            continue
        source_b_seeds.append({'pos': pos, 'aa': new, 'source': 'literature'})

    print(f'  Source A (avGFP→sfGFP mapped, non-forbidden, beneficial): {len(source_a_seeds)}', flush=True)
    print(f'  Source B (sfGFP-aligned literature, non-forbidden): {len(source_b_seeds)}', flush=True)

    seeds_by_pos = {}
    for s in source_a_seeds + source_b_seeds:
        seeds_by_pos.setdefault(s['pos'], []).append(s)
    positions = sorted(seeds_by_pos.keys())

    candidates = []
    seen = set()
    target_per_n = {n: int(round(frac * args.max_candidates))
                    for n, frac in n_muts_dist.items()}

    for n, target in target_per_n.items():
        if n > SF_NMUT_CAP:
            continue
        if n == 1:
            for pos in positions:
                for s in seeds_by_pos[pos]:
                    seq = apply_mutations(wt_seq, [(pos, s['aa'])])
                    if seq == wt_seq or seq in seen:
                        continue
                    seen.add(seq)
                    candidates.append({
                        'sequence': seq,
                        'mutation_set_0based_list': [(pos, s['aa'])],
                        'n_muts': 1, 'seed_source': s['source'],
                    })
            continue
        if len(positions) < n:
            continue
        attempts = 0
        max_attempts = target * 8 + 50
        local_set = set()
        while len(local_set) < target and attempts < max_attempts:
            attempts += 1
            chosen = rng.choice(len(positions), size=n, replace=False)
            ss = []; srcs = set()
            for pi in chosen:
                pool = seeds_by_pos[positions[pi]]
                c_s = pool[int(rng.integers(0, len(pool)))]
                ss.append((c_s['pos'], c_s['aa']))
                srcs.add(c_s['source'])
            key = tuple(sorted(ss))
            if key in local_set:
                continue
            seq = apply_mutations(wt_seq, list(ss))
            if seq == wt_seq or seq in seen:
                continue
            if not (SUBMISSION_MIN_LEN <= len(seq) <= SUBMISSION_MAX_LEN):
                continue
            if any(c not in AA_STANDARD for c in seq):
                continue
            local_set.add(key); seen.add(seq)
            candidates.append({
                'sequence': seq, 'mutation_set_0based_list': list(ss),
                'n_muts': n, 'seed_source': ','.join(sorted(srcs)),
            })

    for c in candidates:
        c['in_exclusion_list'] = c['sequence'] in exclusion_set
        c['in_training_set'] = False

    rows = []
    for c in candidates:
        rows.append({
            'parent': parent, 'source_pool': 'novel',
            'seed_source': c['seed_source'],
            'sequence': c['sequence'],
            'mutation_set_0based_list': c['mutation_set_0based_list'],
            'n_muts': int(c['n_muts']),
            'measured_log10_brightness': float('nan'),
            'in_training_set': False,
            'in_exclusion_list': bool(c['in_exclusion_list']),
        })
    cand_df = pd.DataFrame(rows)
    if cand_df.empty:
        return cand_df, {'parent': 'sfGFP', 'mode': 'sf_ood',
                          'counts': {}, 'wall_time_seconds': time.time() - t_parent}

    cand_df = cand_df.drop_duplicates(subset=['parent', 'sequence']).reset_index(drop=True)
    print(f'  After dedup: {len(cand_df)} candidates', flush=True)

    cand_df['pred_additive'] = np.nan
    cand_df['pred_epistatic'] = np.nan
    cand_df['pred_lgbm'] = np.nan
    cand_df['pred_mean'] = np.nan
    cand_df['calibrated_LCB'] = np.nan
    cand_df['lcb_q25_used'] = np.nan
    cand_df['lcb_bin_name'] = ''
    cand_df['passes_stage_a'] = False
    cand_df['reject_reason'] = ''

    for i in cand_df.index:
        seq = cand_df.at[i, 'sequence']
        n_muts = int(cand_df.at[i, 'n_muts'])
        if cand_df.at[i, 'in_exclusion_list']:
            cand_df.at[i, 'reject_reason'] = 'excluded'; continue
        if n_muts > SF_NMUT_CAP:
            cand_df.at[i, 'reject_reason'] = 'nmuts_above_cap'; continue
        if n_muts < 1:
            cand_df.at[i, 'reject_reason'] = 'no_change'; continue
        if not (SUBMISSION_MIN_LEN <= len(seq) <= SUBMISSION_MAX_LEN):
            cand_df.at[i, 'reject_reason'] = 'length_outside_220_250'; continue
        if any(c not in AA_STANDARD for c in seq):
            cand_df.at[i, 'reject_reason'] = 'stop_or_invalid_aa'; continue
        if not seq.startswith('M'):
            cand_df.at[i, 'reject_reason'] = 'not_start_with_M'; continue
        for pos, _ in cand_df.at[i, 'mutation_set_0based_list']:
            if pos in SF_FORBIDDEN_POS_0BASED:
                cand_df.at[i, 'reject_reason'] = 'sfgfp_forbidden_position'
                break
        if cand_df.at[i, 'reject_reason']:
            continue
        cand_df.at[i, 'passes_stage_a'] = True

    counts = {}
    for reason in ('excluded', 'nmuts_above_cap', 'length_outside_220_250',
                    'stop_or_invalid_aa', 'not_start_with_M',
                    'sfgfp_forbidden_position'):
        counts[reason] = int((cand_df['reject_reason'] == reason).sum())
    counts['passes_stage_a'] = int(cand_df['passes_stage_a'].sum())
    print(f'  Stage A pass (structural only): {counts["passes_stage_a"]}', flush=True)

    if counts['passes_stage_a'] > 0:
        try:
            ridge_add_av, ridge_epi_av, lgbm_av, feat_meta_av, lcb_av = \
                load_models_for_parent(args.models_dir, 'avGFP')
            av_wt = wt_seqs['avGFP']
            scores = stage_a_score(
                cand_df['sequence'].tolist(),
                cand_df['mutation_set_0based_list'].tolist(),
                av_wt, lcb_av['calibration'], feat_meta_av,
                ridge_add_av, ridge_epi_av, lgbm_av,
            )
            cand_df['pred_additive'] = scores['pred_additive']
            cand_df['pred_epistatic'] = scores['pred_epistatic']
            cand_df['pred_lgbm'] = scores['pred_lgbm']
            cand_df['pred_mean'] = scores['pred_mean']
            cand_df['calibrated_LCB'] = scores['calibrated_LCB']
            cand_df['lcb_q25_used'] = scores['lcb_q25_used']
            cand_df['lcb_bin_name'] = scores['lcb_bin_name']
        except Exception as e:
            print(f'  WARNING: avGFP-model scoring of sfGFP candidates failed: {e}', flush=True)

    cand_df['mutation_set_0based'] = cand_df['mutation_set_0based_list'].apply(canonical_mut_str_0based)
    cand_df['mutation_set'] = cand_df['mutation_set_0based_list'].apply(
        lambda ms: canonical_mut_str_1based(ms, wt_seq)
    )
    cand_df['candidate_id'] = [
        candidate_id(parent, row['source_pool'], row['mutation_set_0based'],
                     row['sequence'])
        for _, row in cand_df.iterrows()
    ]

    final_cols = [
        'parent', 'candidate_id', 'source_pool', 'seed_source', 'sequence',
        'mutation_set', 'mutation_set_0based', 'n_muts',
        'in_exclusion_list', 'in_training_set',
        'measured_log10_brightness',
        'pred_additive', 'pred_epistatic', 'pred_lgbm', 'pred_mean',
        'calibrated_LCB', 'lcb_q25_used', 'lcb_bin_name',
        'passes_stage_a', 'reject_reason',
    ]
    cand_df = cand_df[final_cols].copy()

    summary = {
        'parent': parent, 'mode': 'sf_ood',
        'wt_length': len(wt_seq),
        'forbidden_positions_0based': sorted(SF_FORBIDDEN_POS_0BASED),
        'source_a_size': len(source_a_seeds),
        'source_b_size': len(source_b_seeds),
        'counts': counts,
        'wall_time_seconds': time.time() - t_parent,
    }
    print(f'  total: {time.time() - t_parent:.1f}s', flush=True)
    return cand_df, summary


def load_refs(refs_path):
    seqs = {}
    cur = None
    for line in open(refs_path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('>'):
            cur = line[1:].strip()
            seqs[cur] = ''
        elif cur:
            seqs[cur] += line
    return seqs


def load_exclusion(path):
    df = pd.read_csv(path)
    return set(df['Sequence'].values)


def update_manifest_safe(manifest_path, entry):
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
    else:
        man = {'scripts_run': []}
    if 'scripts_run' not in man:
        man['scripts_run'] = []
    man['scripts_run'].append(entry)
    write_json_safe(man, manifest_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parent', required=True)
    ap.add_argument('--mode', choices=['dms', 'sf_ood'], required=True)
    ap.add_argument('--pool', choices=['anchor', 'novel', 'both'], default='both')
    ap.add_argument('--seed-source', default='data,literature,structure')
    ap.add_argument('--max-candidates', type=int, default=20000)
    ap.add_argument('--n-muts-dist', default='1:0.1,2:0.2,3:0.3,4:0.2,5:0.1,6:0.05,7:0.03,8:0.02')
    ap.add_argument('--forbid-positions', default='')
    ap.add_argument('--reconstructed', type=Path, required=True)
    ap.add_argument('--refs', type=Path, required=True)
    ap.add_argument('--models-dir', type=Path, required=True)
    ap.add_argument('--exclusion', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--summary-out', type=Path, default=None)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--manifest', type=Path, default=None)
    args = ap.parse_args()

    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()

    rng = np.random.default_rng(args.seed)
    recon = pd.read_parquet(args.reconstructed)
    wt_seqs = load_refs(args.refs)
    exclusion_set = load_exclusion(args.exclusion)
    print(f'Exclusion list size: {len(exclusion_set)}', flush=True)

    training_seq_sets = {}
    for p in DMS_PARENTS:
        training_seq_sets[p] = set(recon[recon['parent'] == p]['sequence'].values)

    if args.mode == 'dms':
        if args.parent not in DMS_PARENTS:
            print(f'ERROR: --mode dms requires --parent in {DMS_PARENTS}', file=sys.stderr)
            return 2
        cand_df, summary = run_dms_parent(
            args.parent, args, recon, wt_seqs, exclusion_set, training_seq_sets, rng,
        )
    elif args.mode == 'sf_ood':
        if args.parent != 'sfGFP':
            print(f'ERROR: --mode sf_ood requires --parent sfGFP', file=sys.stderr)
            return 2
        cand_df, summary = run_sfgfp_ood(
            args, recon, wt_seqs, exclusion_set, training_seq_sets, rng,
        )
    else:
        print(f'ERROR: unknown mode {args.mode}', file=sys.stderr)
        return 2

    if not cand_df.empty:
        write_parquet_safe(cand_df, args.out)
        print(f'\nWrote {len(cand_df)} candidates to {args.out}', flush=True)
        print(f'  passes_stage_a: {int(cand_df["passes_stage_a"].sum())}', flush=True)

    summary_out = args.summary_out or (args.out.parent / f'{args.parent}_summary.json')
    summary['started_utc'] = started
    summary['completed_utc'] = datetime.now(timezone.utc).isoformat()
    summary['command'] = ' '.join(sys.argv)
    summary['seed'] = args.seed
    summary['n_candidates_emitted'] = int(len(cand_df))
    write_json_safe(summary, summary_out)
    print(f'Wrote summary to {summary_out}', flush=True)

    if args.manifest:
        entry = {
            'script': '04_generate_candidates.py',
            'parent': args.parent, 'mode': args.mode,
            'started_utc': started,
            'completed_utc': datetime.now(timezone.utc).isoformat(),
            'wall_seconds': time.time() - t0,
            'cli': ' '.join(sys.argv),
            'output': str(args.out),
            'summary': str(summary_out),
            'output_sha256': sha256(args.out) if args.out.exists() else None,
            'summary_sha256': sha256(summary_out) if summary_out.exists() else None,
            'n_candidates_emitted': int(len(cand_df)),
            'n_passes_stage_a': int(cand_df['passes_stage_a'].sum()) if not cand_df.empty else 0,
        }
        update_manifest_safe(args.manifest, entry)

    print(f'\nDone in {time.time() - t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
