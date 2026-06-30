# Release checklist

Run from the repository root before publishing:

```bash
python -m compileall -q gfp_design scripts tests
pytest -q
gfp-design --help
gfp-design validate --results results
```

Scan for machine-specific or internal execution paths:

```bash
python scripts/check_release.py
```

Expected result: no match in public files.  Also extract the release archive
into a randomly named directory and repeat `gfp-design --help` and `pytest -q`.
