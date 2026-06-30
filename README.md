# GFP design pipeline

This repository contains the computational workflow used by team **DtT** to
design and rank GFP variants for high fluorescence after heat treatment.  It
combines a data-calibrated brightness model with ESMC, ProteinMPNN and
ThermoMPNN, fuses the three model ranks, and selects a six-sequence portfolio.

The competition data, third-party checkpoints and raw model outputs are not
redistributed.  The final submitted CSV is retained under `results/` together
with a compact metric summary.

## Method at a glance

1. Reconstruct every measured sequence from the supplied 0-based mutation
   labels, including terminal stop-extension records.
2. Fit per-parent additive Ridge, epistatic Ridge and LightGBM brightness
   models.  Calibrate a signed lower confidence bound from held-out residuals.
3. Generate anchor and novel multi-mutant candidates and apply the brightness
   gate.
4. Score retained candidates with ESMC masked marginals, ProteinMPNN sequence
   NLL on the parent backbone, and additive ThermoMPNN single-site ddG.
5. Fuse per-parent ranks with reciprocal-rank fusion (RRF, `k=60`) and select a
   diversity-constrained six-sequence portfolio.

The portfolio labels L1/L2/L3 are internal risk-diversification categories;
they are not competition-defined classes.  See [Methods](docs/METHODS.md) and
[Selection policy](docs/SELECTION_POLICY.md).

## Installation

Python 3.10 or newer is recommended.

```bash
git clone <REPOSITORY_URL>
cd gfp-design
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[models]"
```

PowerShell:

```powershell
git clone <REPOSITORY_URL>
Set-Location gfp-design
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[models]"
```

Install the two upstream structure models separately and record their local
locations:

```bash
git clone https://github.com/dauparas/ProteinMPNN.git external/ProteinMPNN
git clone https://github.com/Kuhlman-Lab/ThermoMPNN.git external/ThermoMPNN
export PROTEINMPNN_HOME="$PWD/external/ProteinMPNN"
export THERMOMPNN_HOME="$PWD/external/ThermoMPNN"
```

ESMC weights are loaded from the pinned Hugging Face revision in the YAML
configuration.  Access to the selected model repository and sufficient GPU
memory are required.

## Input layout

Copy the organiser-provided files to a local data directory (ignored by Git):

```text
data/competition/
├── AAseqs of 5 GFP proteins_20260511.txt
├── GFP_data.xlsx
├── Exclusion_List.csv
├── pdbs/
│   ├── avGFP.pdb
│   ├── amacGFP.pdb
│   ├── cgreGFP.pdb
│   ├── ppluGFP.pdb
│   └── sfGFP.pdb
└── ssm/
    ├── avGFP.parquet
    ├── amacGFP.parquet
    ├── cgreGFP.parquet
    ├── ppluGFP.parquet
    └── sfGFP.parquet
```

Each normalized SSM parquet contains `position` (1-based reference position),
`from_aa`, `to_aa`, and `ddg_pred`.  Run and normalize ThermoMPNN with:

```bash
gfp-design build-ssm \
  --pdb data/competition/pdbs/avGFP.pdb \
  --refs "data/competition/AAseqs of 5 GFP proteins_20260511.txt" \
  --parent avGFP --model-path path/to/thermompnn.pt \
  --out data/competition/ssm/avGFP.parquet
```

If an upstream inference CSV already exists, normalize it without rerunning the
model:

```bash
gfp-design prepare-ssm \
  --raw path/to/ThermoMPNN_inference_avGFP.csv \
  --pdb data/competition/pdbs/avGFP.pdb \
  --refs "data/competition/AAseqs of 5 GFP proteins_20260511.txt" \
  --parent avGFP --out data/competition/ssm/avGFP.parquet
```

Repeat for the five parents.  The command aligns resolved PDB residues to the
competition reference sequence, so unresolved terminal residues do not create
an off-by-one error.

## Configuration and paths

```bash
cp configs/local.example.yaml configs/local.yaml
# edit configs/local.yaml
```

Relative paths resolve against the repository root.  Absolute paths and `~`
remain valid.  Precedence is: CLI `--override` > local YAML > profile YAML >
default YAML.  `GFP_DESIGN_ROOT`, `PROTEINMPNN_HOME` and `THERMOMPNN_HOME` are
supported environment-variable overrides.  No source file depends on a user
name, drive letter, scheduler directory or the original run location.

## Running

Run CPU preprocessing and candidate generation only:

```bash
gfp-design run --config configs/default.yaml --stop-after candidates
```

Run all stages, reusing completed files in `work/`:

```bash
gfp-design run --config configs/default.yaml
```

Resume at a later stage or force a rebuild:

```bash
gfp-design run --config configs/default.yaml --start-at esmc
gfp-design run --config configs/default.yaml --force
```

The smaller development profile uses ESMC-600M and reduced candidate counts:

```bash
gfp-design run --config configs/default.yaml --profile quick
```

Useful independent commands:

```bash
gfp-design validate --results results
gfp-design top-n --parquet results/stage_e_ranked.parquet --lane L1.avGFP --n 5
gfp-design select --config configs/default.yaml \
  --parquet results/stage_e_ranked.parquet --out results/submission_proposed.csv
```

## Tests

```bash
pytest -q
```

The public test suite uses synthetic fixtures and mocked model arithmetic; it
does not download checkpoints or require competition files.

## Reproducibility boundary

The local implementation, configuration, random seeds, score directions and
selection rules are published.  Exact numerical reproduction additionally
requires identical third-party commits, checkpoints, CUDA/PyTorch versions and
input data.  The historical ESMC execution environment was not fully pinned,
so a fresh run may change ESMC scores and downstream ordering.  The immutable
competition output is [submission_official.csv](results/submission_official.csv)
(SHA-256 `92bc63355bce5b9286c8bcba907e8ef639bddbfa480699b0988a20fc5627b221`).

See [Reproducibility](docs/REPRODUCIBILITY.md) for details.

## License

MIT.  Third-party models and competition data remain subject to their own
licenses and access terms.
