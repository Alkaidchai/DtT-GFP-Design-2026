# Local competition data

The organiser-provided inputs and third-party model outputs are not committed.
Create this ignored directory tree:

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

Normalized SSM tables require four columns:

| column | meaning |
|---|---|
| `position` | 1-based position in the competition reference sequence |
| `from_aa` | reference amino acid |
| `to_aa` | mutant amino acid |
| `ddg_pred` | ThermoMPNN single-site prediction |

Use `gfp-design prepare-ssm` to convert an upstream ThermoMPNN CSV and
align structure positions to the competition reference.  See the root README.

All paths may be changed in `configs/local.yaml` or with CLI overrides.  The
runtime `work/`, model caches, and this competition-data subtree are ignored by
Git.
