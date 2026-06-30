# Reproducibility

## What this repository reproduces

The repository publishes the complete local workflow: data reconstruction,
split construction, brightness-model training, candidate generation, three
model adapters, lane assignment, RRF and portfolio selection.  Paths are
configuration-driven and all public tests use synthetic data.

The following are fixed in source or YAML:

- mutation numbering and score directions;
- brightness features, model hyperparameters and random seed;
- LCB residual definition and mutation-count bins;
- ESMC repository/revision and masked-marginal formula;
- ProteinMPNN score-only arguments and delta definition;
- ThermoMPNN strict-missing-value rule;
- RRF constant (`k=60`) and ranking scopes;
- final portfolio policy.

## External requirements

Exact numerical equality also depends on items not redistributed here:

- organiser-provided training/reference/exclusion files;
- PDB coordinate files;
- ESMC access and checkpoint files;
- ProteinMPNN and ThermoMPNN source/checkpoints;
- Python, CUDA, PyTorch and GPU-kernel versions.

Record these in the run manifest when publishing a new run.  The code accepts
external tool roots through YAML or `PROTEINMPNN_HOME` and `THERMOMPNN_HOME`.

## Historical ESMC limitation

The exact ESMC software/runtime snapshot used during the original design run
was not fully recorded.  This repository pins a current local reference
checkpoint and implements the same masked-marginal definition, but fresh ESMC
values and downstream ranks can differ.  This limitation does not change the
frozen competition submission.

## Frozen output

`results/submission_official.csv` is immutable reference output:

```text
SHA-256 92bc63355bce5b9286c8bcba907e8ef639bddbfa480699b0988a20fc5627b221
size    1480 bytes
rows    6
schema  Team_Name,Seq_ID,Sequence
```

Verify it with:

```bash
gfp-design validate --results results
```

## Suggested reproducibility record

For a new run, archive:

1. the merged YAML with personal absolute paths removed;
2. hashes of all organiser inputs and normalized SSM tables;
3. ESMC model revision and Hugging Face cache fingerprint;
4. commits/checkpoint hashes for ProteinMPNN and ThermoMPNN;
5. Python package lock file and GPU/CUDA versions;
6. the generated manifest and Stage A-E parquets.

## Portability check

From a fresh clone in any directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[models]"
cp configs/local.example.yaml configs/local.yaml
gfp-design --help
pytest -q
```

No public file should contain a historical machine path.  Repository releases
run the forbidden-path scan described in `docs/RELEASE_CHECKLIST.md`.
