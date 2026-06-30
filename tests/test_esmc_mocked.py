"""ESMC scoring tests with mocked logits (no GPU)."""
from __future__ import annotations

import numpy as np
import pytest

from gfp_design.backends.esmc import (
    AA_ORDER,
    masked_marginal_delta_from_logits,
    score_candidate_from_logits,
)


def _aa_to_id_identity():
    """Synthetic tokenizer mapping: the 20 AAs occupy ids 0..19."""
    return {a: i for i, a in enumerate(AA_ORDER)}


def _logits_with_peak_at(peak_aa: str, peak: float = 5.0) -> np.ndarray:
    """Return a vocabulary-sized logits vector that is large only at ``peak_aa``."""
    logits = np.zeros(len(AA_ORDER), dtype=np.float64)
    logits[AA_ORDER.index(peak_aa)] = peak
    return logits


def test_masked_marginal_delta_zero_when_parent_equals_mutant():
    aa_to_id = _aa_to_id_identity()
    logits = _logits_with_peak_at("A")
    delta = masked_marginal_delta_from_logits(
        logits, aa_to_id=aa_to_id, parent_aa="A", mutant_aa="A"
    )
    assert delta == pytest.approx(0.0)


def test_masked_marginal_delta_positive_when_mutant_preferred():
    aa_to_id = _aa_to_id_identity()
    # Strong preference for K over A: K logit = 5, others = 0.
    logits = _logits_with_peak_at("K", peak=5.0)
    delta = masked_marginal_delta_from_logits(
        logits, aa_to_id=aa_to_id, parent_aa="A", mutant_aa="K"
    )
    assert delta > 0.0  # mutant more likely than parent


def test_masked_marginal_delta_sign():
    """Sanity: delta is monotone in the gap between mutant and parent logits."""
    aa_to_id = _aa_to_id_identity()
    logits = np.zeros(len(AA_ORDER))
    logits[AA_ORDER.index("K")] = 2.0
    logits[AA_ORDER.index("A")] = 1.0
    delta = masked_marginal_delta_from_logits(
        logits, aa_to_id=aa_to_id, parent_aa="A", mutant_aa="K"
    )
    # Equivalent log-prob difference equals the logit difference because
    # the softmax denominator cancels.
    assert delta == pytest.approx(1.0)


def test_score_candidate_sums_per_position():
    aa_to_id = _aa_to_id_identity()
    # Two mutated positions with equal +1 logit gap each -> sum = 2.0.
    logits_per_position = {
        10: _logits_with_peak_at("K", peak=1.0),
        20: _logits_with_peak_at("K", peak=1.0),
    }
    # Make parent "A" at both positions and mutant "K".
    mutations = [("A", 10, "K"), ("A", 20, "K")]
    total = score_candidate_from_logits(
        logits_per_position, aa_to_id=aa_to_id, mutations=mutations
    )
    assert total == pytest.approx(2.0)


def test_zero_logits_gives_zero_delta():
    aa_to_id = _aa_to_id_identity()
    logits_per_position = {5: np.zeros(len(AA_ORDER))}
    total = score_candidate_from_logits(
        logits_per_position,
        aa_to_id=aa_to_id,
        mutations=[("A", 5, "K")],
    )
    assert total == pytest.approx(0.0)
