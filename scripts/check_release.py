#!/usr/bin/env python3
"""Fail when public text files contain machine-specific execution paths."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "work", ".cache", ".hf_cache"}
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".json", ".csv", ".cff", ".txt"}
TOKENS = [
    "/" + "mnt" + "/",
    "/" + "workspace" + "/",
    "/" + "home" + "/",
    "shared" + "-workspace",
    "user" + "-uploads",
    "user" + "-results",
    "worker" + "-",
    "hpc" + "_",
]
WINDOWS_ABS = re.compile(r"[A-Za-z]:" + re.escape("\\"))


def main() -> int:
    hits: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"LICENSE", ".gitignore"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), 1):
            lower = line.lower()
            if any(token in lower for token in TOKENS) or WINDOWS_ABS.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{line_no}: {line.strip()}")
    if hits:
        print("Machine-specific path scan failed:", file=sys.stderr)
        print("\n".join(hits), file=sys.stderr)
        return 1
    print("Release path scan: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
