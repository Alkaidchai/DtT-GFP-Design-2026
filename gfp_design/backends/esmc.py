"""ESMC sequence-likelihood scoring.

Loads ``biohub/ESMC-6B`` (default) or ``biohub/ESMC-600M`` from the
HuggingFace Hub. On 24 GB GPUs the 6B variant needs ``bfloat16`` and
``batch_size=1``; the defaults in ``configs/default.yaml`` reflect that.

Scoring uses the *masked-marginal* pseudo-log-likelihood: for each
mutated position, mask the residue and read ``log p(mutant_AA | masked
context)`` minus ``log p(WT_AA | masked context)`` from the model's
output distribution. The per-candidate score (``esmc_sum``) is the sum
over all mutated positions.

This file imports ``torch`` and ``transformers`` lazily so the public
package can be imported without them when running ranking-only logic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Canonical amino acid order ESMC uses for masked-marginal arithmetic.
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class ESMCConfig:
    """Subset of config needed to instantiate the backend."""
    repo: str = "biohub/ESMC-6B"
    revision: str = "45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    batch_size: int = 1
    device: str = "cuda"
    mutation_numbering: str = "1-based"


@dataclass
class ESMCFingerprint:
    """Reproducibility fingerprint recorded with every scoring run."""
    repo: str
    revision: str
    dtype: str
    attn_implementation: str
    transformers_version: str = ""
    torch_version: str = ""
    cuda_visible: str = ""

    def to_dict(self) -> dict:
        return {
            "repo": self.repo,
            "revision": self.revision,
            "dtype": self.dtype,
            "attn_implementation": self.attn_implementation,
            "transformers_version": self.transformers_version,
            "torch_version": self.torch_version,
            "cuda_visible": self.cuda_visible,
        }

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2))
        return out


def _load_model(cfg: ESMCConfig):
    """Lazy-import torch + transformers and load the ESMC checkpoint."""
    import os
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[cfg.dtype]

    tokenizer = AutoTokenizer.from_pretrained(cfg.repo, revision=cfg.revision)
    model = AutoModelForMaskedLM.from_pretrained(
        cfg.repo,
        revision=cfg.revision,
        torch_dtype=torch_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map="auto" if cfg.device == "cuda" else None,
    ).eval()

    fp = ESMCFingerprint(
        repo=cfg.repo,
        revision=cfg.revision,
        dtype=cfg.dtype,
        attn_implementation=cfg.attn_implementation,
        transformers_version=__import__("transformers").__version__,
        torch_version=torch.__version__,
        cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    return tokenizer, model, fp


def masked_marginal_delta_from_logits(
    logits: np.ndarray,
    *,
    aa_to_id: dict[str, int],
    parent_aa: str,
    mutant_aa: str,
) -> float:
    """Compute ``log p(mutant | masked) - log p(parent | masked)`` from one
    row of logits (over the model's full vocabulary).

    The logits are stable under any monotonic shift, so we use a
    log-softmax over the 20 canonical amino acid token ids and read the
    difference for the relevant pair.
    """
    aa_ids = np.array([aa_to_id[a] for a in AA_ORDER], dtype=np.int64)
    aa_logits = logits[aa_ids]
    log_z = float(np.log(np.exp(aa_logits - aa_logits.max()).sum()) + aa_logits.max())
    log_probs = aa_logits - log_z
    parent_lp = float(log_probs[AA_ORDER.index(parent_aa)])
    mutant_lp = float(log_probs[AA_ORDER.index(mutant_aa)])
    return mutant_lp - parent_lp


def score_candidate_from_logits(
    logits_per_position: dict[int, np.ndarray],
    *,
    aa_to_id: dict[str, int],
    mutations: Iterable[tuple[str, int, str]],
) -> float:
    """Sum the masked-marginal deltas for a single candidate.

    ``logits_per_position`` maps 1-based position -> logits vector.
    """
    total = 0.0
    for parent_aa, pos, mutant_aa in mutations:
        logits = logits_per_position[pos]
        total += masked_marginal_delta_from_logits(
            logits, aa_to_id=aa_to_id, parent_aa=parent_aa, mutant_aa=mutant_aa
        )
    return total


# Public DataFrame-level API: takes a candidate table and the
# reference sequences, returns a copy with an ``esmc_sum`` column.
# The actual model forward pass is wired in production by ``score_table``
# below. Unit tests should call ``score_candidate_from_logits`` directly
# with synthetic logits, never the GPU code path.
def score_table(
    df: pd.DataFrame,
    parent_seqs: dict[str, str],
    cfg: ESMCConfig | None = None,
    *,
    fingerprint_path: str | Path | None = None,
) -> pd.DataFrame:  # pragma: no cover - GPU code path
    """Run ESMC masked-marginal scoring across an entire candidate table.

    Requires ``torch`` and ``transformers`` and a CUDA device. The CPU
    fallback is intentionally not implemented because the 6B model is
    not usable on CPU at practical timescales.
    """
    if cfg is None:
        cfg = ESMCConfig()

    import torch

    tokenizer, model, fingerprint = _load_model(cfg)
    if fingerprint_path:
        fingerprint.write(fingerprint_path)

    aa_to_id = {a: int(tokenizer.convert_tokens_to_ids(a)) for a in AA_ORDER}

    # Per-parent: tokenize, then iterate positions of interest, mask each,
    # forward once, collect logits, score every candidate touching that
    # position. We group candidates by parent and by set-of-positions to
    # share masked forward passes.
    out_scores: dict[str, float] = {}
    from .. import candidates as _candidates_mod

    for parent, parent_seq in parent_seqs.items():
        sub = df[df["parent"] == parent]
        if sub.empty:
            continue
        all_positions = set()
        per_cand_mutations: dict[str, list[tuple[str, int, str]]] = {}
        for cid, mut_str in zip(sub["candidate_id"], sub["mutation_set"]):
            muts = _candidates_mod.parse_mutation_set(
                mut_str, numbering=cfg.mutation_numbering
            )
            for from_aa, pos, _ in muts:
                if not 1 <= pos <= len(parent_seq):
                    raise IndexError(
                        f"{cid}: mutation position {pos} outside {parent} length {len(parent_seq)}"
                    )
                if parent_seq[pos - 1] != from_aa:
                    raise ValueError(
                        f"{cid}: mutation token expects {from_aa} at {parent}:{pos}, "
                        f"found {parent_seq[pos - 1]}"
                    )
            per_cand_mutations[cid] = muts
            for _, pos, _ in muts:
                all_positions.add(pos)

        token_ids = tokenizer(parent_seq, return_tensors="pt").input_ids.to(model.device)
        mask_id = int(tokenizer.mask_token_id)

        logits_per_position: dict[int, np.ndarray] = {}
        with torch.no_grad():
            for pos in sorted(all_positions):
                masked = token_ids.clone()
                masked[0, pos] = mask_id  # +1 offset for BOS token
                out = model(masked).logits
                logits_per_position[pos] = (
                    out[0, pos].detach().to(torch.float32).cpu().numpy()
                )

        for cid, muts in per_cand_mutations.items():
            out_scores[cid] = score_candidate_from_logits(
                logits_per_position, aa_to_id=aa_to_id, mutations=muts
            )

    result = df.copy()
    result["esmc_sum"] = result["candidate_id"].map(out_scores)
    return result
