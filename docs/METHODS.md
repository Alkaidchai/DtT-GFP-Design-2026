# Methods

## Objective

For one sequence, the competition score simplifies to

```text
(F_initial / F_initial_WT) * (F_final / F_initial)
= F_final / F_initial_WT
```

provided that `F_initial >= 0.30 * F_initial_WT`; otherwise the score is zero.
The computational objective was therefore to preserve a strong brightness
margin while enriching for variants likely to remain folded after heating.

## Data reconstruction

`scripts/01_reconstruct_validate.py` reads the supplied workbook and applies
mutation labels directly as 0-based reference-sequence indices.  It validates
the declared wild-type residue before every substitution.  A token of the form
`*N{AA}` at `N == len(WT)` is treated as a one-residue terminal extension.

`scripts/02_build_splits.py` creates three deterministic evaluation schemes:

- leave mutation count 1, 2 or 3 out;
- leave each of the 20 most frequently mutated positions out;
- leave mutation-count bins `{1}`, `{2}`, `{3}`, `{4,5}`, `{6,7,8}` out.

Rows outside the specified held-out groups remain train-only (`fold=-1`).

## Brightness model and lower confidence bound

For each measured parent (avGFP, amacGFP, cgreGFP and ppluGFP), the sequence is
encoded by its amino acid at every reference position.  The ensemble contains:

- additive Ridge regression;
- Ridge regression with the 200 most frequent position-pair indicators;
- LightGBM on additive features.

The ensemble prediction is the arithmetic mean.  Each lower-confidence-bound
fold is refit without its held-out rows.  With residual

```text
residual = true_log10_brightness - predicted_log10_brightness
```

the signed calibration term is the 25th percentile within the corresponding
mutation-count bin:

```text
calibrated_LCB = pred_mean + q25(residual)
```

The sign is retained; no absolute value is applied.

## Candidate generation

`scripts/04_generate_candidates.py` combines measured positive single-site
seeds, curated structural/literature seeds and sampled multi-site combinations.
Measured multi-mutants form an anchor pool; previously unmeasured combinations
form a novel pool.  Candidates are deduplicated by full amino-acid sequence,
checked against the exclusion list and scored by the brightness ensemble.

sfGFP has no dedicated brightness training block, so it is handled as an
out-of-distribution parent and receives sequence/structure filters downstream.

## ESMC sequence score

At every mutated site, the parent residue is masked and the model supplies

```text
delta = log P(mutant_aa | masked parent context)
      - log P(parent_aa | masked parent context)
esmc_sum = sum(delta over candidate mutations)
```

Higher is better.  The public default is the pinned ESMC-6B revision in
`configs/default.yaml`; the quick profile uses ESMC-600M.

## ProteinMPNN structure score

The upstream ProteinMPNN parser converts each single-chain parent PDB to JSONL.
The parsed backbone is duplicated for the WT and each candidate, with only the
sequence fields changed.  ProteinMPNN runs in score-only mode.  The reported
metric is

```text
mpnn_delta_nll = NLL(candidate) - NLL(parent_WT)
```

Lower is better.  All subprocess calls use argument arrays and explicit local
tool paths.

## ThermoMPNN stability score

ThermoMPNN is run as a saturation single-mutant scan on each parent backbone.
Raw structure-index positions are aligned to the competition reference by
`gfp-design prepare-ssm`.  For a multi-mutant candidate:

```text
thermo_ddg_sum = sum(single-site predicted ddG)
```

This is an additive approximation, not a prediction of multi-mutant Tm.  If
any required single-site lookup is absent, the entire sum is NaN; missing
terms are never silently treated as zero.  Lower is interpreted as more
stabilising.

## Lane assignment and reciprocal-rank fusion

The internal lane labels implement risk diversification.  They do not alter
the competition score.  Eligibility uses parent identity, mutation count,
brightness LCB and (for sfGFP/L3) additional model thresholds.

Within each parent, candidates receive three ranks: ESMC descending,
ProteinMPNN delta ascending and ThermoMPNN sum ascending.  Missing ranks
contribute zero to

```text
RRF = sum(1 / (60 + tool_rank))
```

Lane rank is descending RRF within `(parent, primary_lane)`.  The final
portfolio policy is documented in [SELECTION_POLICY.md](SELECTION_POLICY.md).
