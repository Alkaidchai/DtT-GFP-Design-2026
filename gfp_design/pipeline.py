"""Portable end-to-end pipeline orchestration.

CPU preprocessing is delegated to the tested command-line scripts under
``scripts/``.  GPU stages call the local Python backends in this package.  All
locations come from the merged YAML configuration; no scheduler or historical
execution directory is required.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Mapping

import pandas as pd

from . import candidates as candidate_mod
from . import config as config_mod
from . import final_selection, lanes, ranking, refs
from .backends.esmc import ESMCConfig, score_table as score_esmc
from .backends.proteinmpnn import ProteinMPNNConfig, compute_mpnn_delta
from .backends.thermompnn import ThermoMPNNConfig, load_ssm_table, score_table as score_thermo


STAGES = (
    "reconstruct", "splits", "brightness", "candidates", "esmc",
    "proteinmpnn", "thermompnn", "ranking", "selection",
)


def _run(args: list[str]) -> None:
    subprocess.run([str(a) for a in args], check=True)


def _required(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def _write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="zstd")
    return path


def _policy(cfg: Mapping) -> final_selection.SelectionPolicy:
    policy_cfg = cfg.get("selection_policy", {})
    rules = policy_cfg.get("rules", {})
    floors = {
        lane: meta["lcb_floor"]
        for lane, meta in cfg.get("lanes", {}).items()
        if "lcb_floor" in meta
    }
    return final_selection.SelectionPolicy(
        composition=policy_cfg.get("composition", {}),
        lane_source_pool=policy_cfg.get("lane_source_pool", {}),
        no_new_cysteine=rules.get("no_new_cysteine", True),
        f167v_max=rules.get("f167v_max", 1),
        l1_secondary_lcb_margin_min=rules.get("l1_secondary_lcb_margin_min", 0.30),
        l1_secondary_thermo_max=rules.get("l1_secondary_thermo_max", 0.0),
        l3_hybrid_thermo_filter=rules.get("l3_hybrid_thermo_filter", True),
        require_lane_confidence_full=rules.get("require_lane_confidence_full", True),
        lane_floors=floors,
    )


def run_pipeline(
    cfg: Mapping,
    *,
    start_at: str = "reconstruct",
    stop_after: str = "selection",
    force: bool = False,
) -> dict[str, str]:
    """Execute the configured stages and return a map of produced artifacts."""
    if start_at not in STAGES or stop_after not in STAGES:
        raise ValueError(f"Stages must be chosen from {STAGES}")
    start_i, stop_i = STAGES.index(start_at), STAGES.index(stop_after)
    if start_i > stop_i:
        raise ValueError("start_at must not come after stop_after")
    enabled = set(STAGES[start_i : stop_i + 1])

    root = config_mod.effective_project_root(cfg)
    paths = config_mod.resolve_config_paths(cfg)
    competition = paths["competition_dir"]
    work = paths["work_dir"]
    out = paths["out_dir"]
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    scripts = root / "scripts"
    manifest = work / "manifest" / "run_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)

    inputs = cfg.get("inputs", {})
    refs_txt = _required(competition / inputs.get("references", "AAseqs of 5 GFP proteins_20260511.txt"), "reference sequences")
    xlsx = _required(competition / inputs.get("brightness", "GFP_data.xlsx"), "brightness workbook")
    exclusion = _required(competition / inputs.get("exclusion", "Exclusion_List.csv"), "exclusion list")
    parent_seqs = refs.load_refs(refs_txt)
    refs_fasta = work / "data" / "refs.fasta"
    refs.to_fasta(parent_seqs, refs_fasta)

    reconstructed = work / "data" / "reconstructed.parquet"
    topseqs = work / "data" / "beforetopseqs.parquet"
    if "reconstruct" in enabled and (force or not reconstructed.exists()):
        _run([
            sys.executable, scripts / "01_reconstruct_validate.py",
            "--in", xlsx, "--refs", refs_fasta, "--out", reconstructed,
            "--top-seqs-out", topseqs,
            "--report", work / "data" / "reconstruction_report.txt",
            "--manifest", manifest,
        ])

    splits_dir = work / "data" / "splits"
    if "splits" in enabled and (force or not (splits_dir / "ppluGFP_leave_n_out.parquet").exists()):
        _run([
            sys.executable, scripts / "02_build_splits.py",
            "--in", _required(reconstructed, "reconstructed data"),
            "--out", splits_dir,
            "--summary-csv", work / "data" / "splits_summary.csv",
            "--seed", str(cfg.get("pipeline", {}).get("random_seed", 42)),
            "--manifest", manifest,
        ])

    models_dir = work / "models"
    if "brightness" in enabled and (force or not (models_dir / "ppluGFP" / "lgbm.joblib").exists()):
        _run([
            sys.executable, scripts / "03_train_brightness_models.py",
            "--reconstructed", _required(reconstructed, "reconstructed data"),
            "--splits-dir", _required(splits_dir, "split directory"),
            "--refs", refs_fasta, "--out", models_dir,
            "--seed", str(cfg.get("pipeline", {}).get("random_seed", 42)),
            "--manifest", manifest,
        ])

    candidates_dir = work / "candidates"
    candidate_files: list[Path] = []
    budgets = cfg.get("candidates", {}).get("max_per_parent", {})
    for parent in cfg.get("pipeline", {}).get("parents", list(parent_seqs)):
        dest = candidates_dir / f"{parent}.parquet"
        candidate_files.append(dest)
        if "candidates" not in enabled or (dest.exists() and not force):
            continue
        mode = "sf_ood" if parent == "sfGFP" else "dms"
        _run([
            sys.executable, scripts / "04_generate_candidates.py",
            "--parent", parent, "--mode", mode, "--pool", "both",
            "--max-candidates", str(budgets.get(parent, 20000)),
            "--reconstructed", _required(reconstructed, "reconstructed data"),
            "--refs", refs_fasta, "--models-dir", _required(models_dir, "brightness models"),
            "--exclusion", exclusion, "--out", dest,
            "--summary-out", candidates_dir / f"{parent}_summary.json",
            "--seed", str(cfg.get("pipeline", {}).get("random_seed", 42)),
            "--manifest", manifest,
        ])

    stage_a_path = work / "stage_a.parquet"
    if "candidates" in enabled and (force or not stage_a_path.exists()):
        stage_a = pd.concat([pd.read_parquet(_required(p, "candidate table")) for p in candidate_files], ignore_index=True)
        stage_a = stage_a[stage_a["passes_stage_a"]].reset_index(drop=True)
        _write_parquet(stage_a, stage_a_path)

    stage_b_path = work / "stage_b.parquet"
    if "esmc" in enabled and (force or not stage_b_path.exists()):
        model_cfg = cfg.get("models", {}).get("esmc", {})
        esmc_cfg = ESMCConfig(
            repo=model_cfg.get("repo", "biohub/ESMC-6B"),
            revision=model_cfg.get("revision", "main"),
            dtype=model_cfg.get("dtype", "bfloat16"),
            attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
            batch_size=int(model_cfg.get("batch_size", 1)),
            device=model_cfg.get("device", "cuda"),
            mutation_numbering=model_cfg.get("mutation_numbering", "0-based"),
        )
        scored = score_esmc(
            pd.read_parquet(_required(stage_a_path, "Stage-A candidates")),
            parent_seqs, esmc_cfg,
            fingerprint_path=work / "esmc_fingerprint.json",
        )
        targets = cfg.get("stage_b", {}).get("keep_per_parent", {})
        if targets:
            chunks = []
            for parent, sub in scored.groupby("parent", sort=False):
                chunks.append(sub.nlargest(int(targets.get(parent, len(sub))), "esmc_sum"))
            scored = pd.concat(chunks, ignore_index=True)
        _write_parquet(scored, stage_b_path)

    stage_c_path = work / "stage_c.parquet"
    if "proteinmpnn" in enabled and (force or not stage_c_path.exists()):
        mp = cfg.get("models", {}).get("proteinmpnn", {})
        mpnn_cfg = ProteinMPNNConfig(
            backbone_dir=str(paths["pdb_dir"]),
            proteinmpnn_home=mp.get("home"),
            python_executable=mp.get("python_executable", sys.executable),
            num_seq_per_target=int(mp.get("num_seq_per_target", 1)),
            batch_size=int(mp.get("batch_size", 1)),
            seed=int(cfg.get("pipeline", {}).get("random_seed", 42)),
        )
        scored = compute_mpnn_delta(
            pd.read_parquet(_required(stage_b_path, "Stage-B table")), parent_seqs, mpnn_cfg
        )
        _write_parquet(scored, stage_c_path)

    stage_d_path = work / "stage_d.parquet"
    if "thermompnn" in enabled and (force or not stage_d_path.exists()):
        th = cfg.get("models", {}).get("thermompnn", {})
        thermo_cfg = ThermoMPNNConfig(
            ssm_dir=str(paths["ssm_dir"]),
            nan_policy=th.get("nan_policy", "strict"),
            mutation_numbering=th.get("mutation_numbering", "0-based"),
        )
        ssm = {
            parent: load_ssm_table(_required(paths["ssm_dir"] / f"{parent}.parquet", f"{parent} normalized SSM table"))
            for parent in parent_seqs
        }
        scored = score_thermo(
            pd.read_parquet(_required(stage_c_path, "Stage-C table")), ssm, thermo_cfg
        )
        _write_parquet(scored, stage_d_path)

    stage_e_path = out / "stage_e_ranked.parquet"
    if "ranking" in enabled and (force or not stage_e_path.exists()):
        table = pd.read_parquet(_required(stage_d_path, "Stage-D table"))
        table = candidate_mod.annotate_new_cys(
            table, parent_seqs, numbering="0-based"
        )
        table = lanes.assign_primary_lanes(table, cfg)
        table = ranking.full_rrf_pipeline(
            table, k=int(cfg.get("ranking", {}).get("rrf", {}).get("k", 60))
        )
        _write_parquet(table, stage_e_path)

    proposed = out / "submission_proposed.csv"
    if "selection" in enabled and (force or not proposed.exists()):
        result = final_selection.select_portfolio(
            pd.read_parquet(_required(stage_e_path, "Stage-E table")), _policy(cfg)
        )
        if result["status"] != "match":
            (out / "selection_status.json").write_text(
                json.dumps(result, indent=2, default=str), encoding="utf-8"
            )
            raise RuntimeError(
                "Selection policy could not fill all six slots; inspect "
                f"{out / 'selection_status.json'}."
            )
        submission = final_selection.to_submission_csv(
            result, team_name=cfg.get("team", {}).get("name", "DtT")
        )
        submission.to_csv(proposed, index=False, lineterminator="\n")
        (out / "selection_status.json").write_text(
            json.dumps({k: v for k, v in result.items() if k != "selected"}, indent=2, default=str),
            encoding="utf-8",
        )

    return {
        "stage_a": str(stage_a_path), "stage_b": str(stage_b_path),
        "stage_c": str(stage_c_path), "stage_d": str(stage_d_path),
        "stage_e": str(stage_e_path), "submission": str(proposed),
    }
