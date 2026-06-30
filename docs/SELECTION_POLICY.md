# Selection policy

The final step selects six complementary candidates rather than six near-
duplicates.  The runtime source of truth is `selection_policy` in
`configs/default.yaml`; this document explains the policy.

The L1/L2/L3 labels are internal portfolio categories, not competition rules.

## Composition

| Category | Count | Source pool |
|---|---:|---|
| L1.avGFP | 2 | novel |
| L1.sfGFP | 1 | novel |
| L2.amacGFP | 1 | anchor |
| L2.ppluGFP | 1 | novel |
| L3.avGFP | 1 | novel |

## Rules shared by every slot

- Reject an exact match to the organiser exclusion list.
- Reject a sequence introducing a new cysteine.
- Require all three model scores (`lane_confidence == "full"`).
- Use at most one candidate from the ppluGFP F167V family.
- Never select the same candidate twice.

## Category eligibility

- `L1.avGFP`: avGFP, 1--4 mutations, above the configured LCB floor.
- `L1.sfGFP`: sfGFP, 1--3 mutations, above the three avGFP-derived
  sequence/structure score thresholds.
- `L2.amacGFP` and `L2.ppluGFP`: 3--6 mutations and above the corresponding
  LCB floor.
- `L3.avGFP`: avGFP, 4--8 mutations, above its LCB floor and in the most
  stabilising configured ThermoMPNN percentile among eligible candidates.

Where L1 and L3 overlap at four mutations, L1 is assigned first.

## Slot-specific rules

The second `L1.avGFP` pick must exceed its LCB floor by at least 0.30 log10
units and have `thermo_ddg_sum <= 0`.  This keeps the second safety pick from
being merely a high-RRF but low-margin sequence.

For `L3.avGFP`, candidates must have `thermo_ddg_sum < 0`; the first remaining
candidate in descending RRF order is selected.

All other slots walk the relevant source pool in ascending lane rank until a
candidate passes the shared rules.

If any slot cannot be filled, the pipeline writes `selection_status.json` and
stops instead of emitting a malformed submission.
