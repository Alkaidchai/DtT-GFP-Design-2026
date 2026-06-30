#!/usr/bin/env python3
"""
06_validate_submission.py — final-submission validator.

Required checks:
  (a) exactly 3 columns: Team_Name, Seq_ID, Sequence (header order locked).
  (b) exactly 6 data rows.
  (c) every sequence has 220 ≤ len ≤ 250.
  (d) every sequence starts with M.
  (e) every sequence uses only the 20 standard AAs (uppercase).
  (f) no `*` or whitespace inside any sequence.
  (g) no sequence exact-matches any entry in Exclusion_List.csv.
  (h) all 6 sequences are mutually distinct.

Additional defensive checks (not contractually required, but final sanity):
  (i) Team_Name is the same on every row (no mixed-team submissions).
  (j) Seq_ID values are 1..6 (or at least 6 unique IDs).
  (k) UTF-8 decodable, no BOM, no embedded NUL.

Exit code:
  0 = PASS (write/print 'PASS' and exit)
  1 = FAIL (print structured error report listing every failed check)

Usage:
  python 06_validate_submission.py \
    --submission submission.csv \
    --exclusion data/competition/Exclusion_List.csv \
    [--manifest manifest/run_manifest.json]   # optional; only logs if present
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')
REQUIRED_COLS = ('Team_Name', 'Seq_ID', 'Sequence')
N_REQUIRED_ROWS = 6
LEN_MIN, LEN_MAX = 220, 250
WHITESPACE_RE = re.compile(r'\s')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_exclusion(path: Path) -> set[str]:
    # Use csv module to avoid pandas dependency at submission time
    seqs: set[str] = set()
    with open(path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return seqs
        # Find sequence column
        seq_idx = None
        for i, h in enumerate(header):
            if 'seq' in h.strip().lower():
                seq_idx = i
                break
        if seq_idx is None:
            # No header? Treat first column as sequence.
            seqs.add(header[0].strip())
            seq_idx = 0
        for row in reader:
            if len(row) > seq_idx:
                seqs.add(row[seq_idx].strip())
    return seqs


def validate(submission_path: Path, exclusion_path: Path) -> list[str]:
    """Run all checks. Returns list of failure messages (empty = pass)."""
    failures: list[str] = []

    # (k) UTF-8 decodable, no BOM, no NUL
    raw = submission_path.read_bytes()
    if raw.startswith(b'\xef\xbb\xbf'):
        failures.append('(k) submission.csv starts with a UTF-8 BOM')
    if b'\x00' in raw:
        failures.append('(k) submission.csv contains a NUL byte')
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as e:
        failures.append(f'(k) submission.csv is not UTF-8: {e}')
        return failures  # cannot continue

    # Parse CSV
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        failures.append('CSV is empty')
        return failures

    # (a) header check
    header = tuple(rows[0])
    if header != REQUIRED_COLS:
        failures.append(f'(a) header is {header}, expected {REQUIRED_COLS}')
    data = rows[1:]

    # Strip trailing empty rows (common Excel export quirk)
    while data and all((not cell or not cell.strip()) for cell in data[-1]):
        data.pop()

    # (b) row count
    if len(data) != N_REQUIRED_ROWS:
        failures.append(f'(b) expected {N_REQUIRED_ROWS} data rows, got {len(data)}')

    # If we don't have a valid header or row count, we can still check
    # per-sequence properties on whatever data we do have. Continue.

    exclusion_set = load_exclusion(exclusion_path)
    seen_sequences: list[str] = []
    team_names: set[str] = set()
    seq_ids: set[str] = set()

    for i, row in enumerate(data, start=1):
        loc = f'row {i}'
        # Each row should have exactly 3 fields
        if len(row) != 3:
            failures.append(f'({loc}) has {len(row)} fields, expected 3: {row!r}')
            continue
        team, sid, seq = row[0].strip(), row[1].strip(), row[2]   # don't strip seq yet — want raw

        team_names.add(team)
        seq_ids.add(sid)

        # (f-raw) detect whitespace BEFORE stripping (would have masked the violation)
        if WHITESPACE_RE.search(seq):
            failures.append(f'({loc}) (f) sequence contains whitespace')
        seq = seq.strip()  # now safe to strip

        if not seq:
            failures.append(f'({loc}) sequence is empty')
            continue

        seen_sequences.append(seq)

        # (c) length
        if not (LEN_MIN <= len(seq) <= LEN_MAX):
            failures.append(f'({loc}) (c) length {len(seq)} not in [{LEN_MIN}, {LEN_MAX}]')

        # (d) starts with M
        if not seq.startswith('M'):
            failures.append(f"({loc}) (d) does not start with 'M': starts with {seq[:1]!r}")

        # (e) alphabet
        bad_chars = set(seq) - STANDARD_AA
        if bad_chars:
            failures.append(f'({loc}) (e) contains non-standard chars: {sorted(bad_chars)}')

        # (f) explicit '*' or whitespace check (whitespace already caught above)
        if '*' in seq:
            failures.append(f"({loc}) (f) contains '*'")

        # (g) exclusion
        if seq in exclusion_set:
            failures.append(f'({loc}) (g) exact match to an entry in Exclusion_List.csv')

    # (h) mutual distinctness
    if len(seen_sequences) != len(set(seen_sequences)):
        # Find which ones are duplicated
        counts = {s: seen_sequences.count(s) for s in set(seen_sequences)}
        dups = {k: v for k, v in counts.items() if v > 1}
        failures.append(f'(h) duplicate sequences: {len(dups)} unique seqs appear >1 time')

    # (i) defensive: single team
    if len(team_names) > 1:
        failures.append(f'(i) multiple team names: {team_names}')

    # (j) defensive: 6 unique Seq_IDs
    if len(seq_ids) != N_REQUIRED_ROWS:
        failures.append(f'(j) expected {N_REQUIRED_ROWS} unique Seq_IDs, got {len(seq_ids)}: {seq_ids}')

    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', required=True, type=Path)
    ap.add_argument('--exclusion', required=True, type=Path,
                    help='Exclusion_List.csv path (135,414 entries expected)')
    ap.add_argument('--manifest', type=Path, default=None,
                    help='optional run_manifest.json to append result to')
    args = ap.parse_args()

    if not args.submission.exists():
        print(f'ERROR: submission not found: {args.submission}', file=sys.stderr)
        return 2
    if not args.exclusion.exists():
        print(f'ERROR: exclusion list not found: {args.exclusion}', file=sys.stderr)
        return 2

    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat()

    failures = validate(args.submission, args.exclusion)

    wall = time.time() - t0
    ended = datetime.now(timezone.utc).isoformat()

    if args.manifest is not None and args.manifest.parent.exists():
        try:
            m = json.loads(args.manifest.read_text()) if args.manifest.exists() else {'scripts_run': []}
        except json.JSONDecodeError:
            m = {'scripts_run': []}
        m.setdefault('scripts_run', []).append({
            'script': '06_validate_submission.py',
            'started': started, 'ended': ended, 'wall_seconds': round(wall, 3),
            'cmd': ' '.join(sys.argv),
            'exit_code': 0 if not failures else 1,
            'inputs': {
                'submission_sha256': sha256(args.submission),
                'exclusion_sha256': sha256(args.exclusion),
            },
            'validation_failures': failures,
        })
        payload = json.dumps(m, indent=2, default=str)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(payload, encoding='utf-8')

    if not failures:
        print(f'PASS: {args.submission} satisfies all submission checks ({wall:.2f}s)')
        return 0

    print(f'FAIL: {args.submission} has {len(failures)} violations:')
    for f in failures:
        print(f'  - {f}')
    return 1


if __name__ == '__main__':
    sys.exit(main())
