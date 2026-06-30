"""``gfp-design`` command-line interface."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import click
import pandas as pd

from . import __version__
from . import config as _config
from . import final_selection as _final
from . import refs as _refs
from . import validation as _validation
from . import pipeline as _pipeline
from . import pdb_mapping as _pdb_mapping
from .backends.thermompnn import ThermoMPNNConfig, generate_ssm


def _load_cfg(
    config_path: Path, profile: str | None, overrides: list[str]
) -> dict:
    """Helper: load YAML + optional profile + overrides into one dict."""
    parsed = [_config.parse_override(o) for o in overrides]
    cfg = _config.load_config(config_path, profile=profile)
    return _config.apply_dotted_overrides(cfg, parsed)


@click.group()
@click.version_option(__version__, prog_name="gfp-design")
def main() -> None:
    """GFP variant design pipeline."""


@main.command()
@click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--profile", default=None, help="Profile under configs/profiles/.")
@click.option("--override", "-O", multiple=True, help="key.path=value override.")
@click.option("--out", "out_dir", type=click.Path(path_type=Path), default=None,
              help="Override paths.out_dir.")
@click.option("--start-at", type=click.Choice(_pipeline.STAGES), default="reconstruct", show_default=True)
@click.option("--stop-after", type=click.Choice(_pipeline.STAGES), default="selection", show_default=True)
@click.option("--force", is_flag=True, help="Recompute stages even when cached outputs exist.")
def run(
    config_path: Path,
    profile: str | None,
    override: tuple[str, ...],
    out_dir: Path | None,
    start_at: str,
    stop_after: str,
    force: bool,
) -> None:
    """Run the end-to-end pipeline (pre-stages + Stage A through final selection)."""
    cfg = _load_cfg(config_path, profile, list(override))
    if out_dir is not None:
        cfg = _config.apply_dotted_overrides(
            cfg, [("paths.out_dir", str(out_dir))]
        )

    try:
        artifacts = _pipeline.run_pipeline(
            cfg, start_at=start_at, stop_after=stop_after, force=force
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(artifacts, indent=2))


@main.command()
@click.option(
    "--results",
    "results_dir",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Directory containing submission_official.csv and stage_validation_summary.json.",
)
def validate(results_dir: Path) -> None:
    """Validate the contents of ``results/`` against published invariants."""
    frozen = results_dir / "submission_official.csv"
    if not frozen.exists():
        raise click.ClickException(f"Frozen submission not found: {frozen}")

    info = _validation.check_frozen_submission(frozen)
    click.echo(json.dumps(info, indent=2))
    if not (info["sha256_match"] and info["size_match"]):
        raise click.ClickException("Frozen submission integrity check FAILED.")

    summary = results_dir / "stage_validation_summary.json"
    if summary.exists():
        click.echo(
            f"[validate] stage_validation_summary.json: {summary.stat().st_size} bytes"
        )
    final_table = results_dir / "final6_summary.csv"
    if final_table.exists():
        click.echo(f"[validate] final6_summary.csv: {final_table.stat().st_size} bytes")
    click.echo("[validate] OK.")


@main.command(name="top-n")
@click.option(
    "--parquet", "parquet_path",
    type=click.Path(exists=True, path_type=Path), required=True,
    help="Stage E rrf parquet to read.",
)
@click.option("--lane", required=True, help="Lane label (e.g. L1.avGFP).")
@click.option("--n", default=3, show_default=True, type=int)
def top_n(parquet_path: Path, lane: str, n: int) -> None:
    """Print top-N candidates per (parent, primary_lane)."""
    df = pd.read_parquet(parquet_path)
    sub = df[df["primary_lane"] == lane].sort_values("rrf_rank_in_lane").head(n)
    cols = ["candidate_id", "mutation_set", "n_muts", "calibrated_LCB",
            "thermo_ddg_sum", "rrf_total", "rrf_rank_in_lane"]
    keep = [c for c in cols if c in sub.columns]
    click.echo(sub[keep].to_string(index=False))


@main.command(name="prepare-ssm")
@click.option("--raw", "raw_csv", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--pdb", "pdb_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--refs", "refs_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--parent", required=True)
@click.option("--chain", default="A", show_default=True)
@click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
def prepare_ssm(raw_csv: Path, pdb_path: Path, refs_path: Path, parent: str, chain: str, out_path: Path) -> None:
    """Normalize one upstream ThermoMPNN SSM CSV to reference coordinates."""
    parent_seqs = _refs.load_refs(refs_path)
    if parent not in parent_seqs:
        raise click.ClickException(f"Unknown parent {parent!r}")
    table = _pdb_mapping.normalize_thermompnn_ssm(
        raw_csv, pdb_path, parent_seqs[parent], chain=chain
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path, index=False, compression="zstd")
    click.echo(f"[prepare-ssm] wrote {out_path} ({len(table)} rows)")


@main.command(name="build-ssm")
@click.option("--pdb", "pdb_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--refs", "refs_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--parent", required=True)
@click.option("--chain", default="A", show_default=True)
@click.option("--thermompnn-home", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--model-path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--python-executable", default=sys.executable, show_default=True)
@click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
def build_ssm(
    pdb_path: Path,
    refs_path: Path,
    parent: str,
    chain: str,
    thermompnn_home: Path | None,
    model_path: Path,
    python_executable: str,
    out_path: Path,
) -> None:
    """Run ThermoMPNN SSM inference and normalize reference positions."""
    home = str(thermompnn_home) if thermompnn_home else os.environ.get("THERMOMPNN_HOME")
    cfg = ThermoMPNNConfig(
        ssm_dir=str(out_path.parent),
        chain_id=chain,
        thermompnn_home=home,
        model_path=str(model_path),
        python_executable=python_executable,
    )
    parent_seqs = _refs.load_refs(refs_path)
    if parent not in parent_seqs:
        raise click.ClickException(f"Unknown parent {parent!r}")
    with tempfile.TemporaryDirectory(prefix="gfp_thermo_") as tmp:
        raw_csv = generate_ssm(pdb_path, tmp, cfg)
        table = _pdb_mapping.normalize_thermompnn_ssm(
            raw_csv, pdb_path, parent_seqs[parent], chain=chain
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path, index=False, compression="zstd")
    click.echo(f"[build-ssm] wrote {out_path} ({len(table)} rows)")


@main.command()
@click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--profile", default=None)
@click.option("--override", "-O", multiple=True)
@click.option("--parquet", "parquet_path", type=click.Path(exists=True, path_type=Path), required=True,
              help="Stage E rrf parquet input.")
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None)
def select(
    config_path: Path,
    profile: str | None,
    override: tuple[str, ...],
    parquet_path: Path,
    out_path: Path | None,
) -> None:
    """Apply the selection policy on an existing Stage E parquet."""
    cfg = _load_cfg(config_path, profile, list(override))
    policy_cfg = cfg.get("selection_policy", {})
    rules = policy_cfg.get("rules", {})
    lane_floors = {
        lane: meta.get("lcb_floor")
        for lane, meta in cfg.get("lanes", {}).items()
        if "lcb_floor" in meta
    }

    policy = _final.SelectionPolicy(
        composition=policy_cfg.get("composition", {}),
        lane_source_pool=policy_cfg.get("lane_source_pool", {}),
        no_new_cysteine=rules.get("no_new_cysteine", True),
        f167v_max=rules.get("f167v_max", 1),
        l1_secondary_lcb_margin_min=rules.get(
            "l1_secondary_lcb_margin_min", 0.30
        ),
        l1_secondary_thermo_max=rules.get("l1_secondary_thermo_max", 0.0),
        l3_hybrid_thermo_filter=rules.get("l3_hybrid_thermo_filter", True),
        require_lane_confidence_full=rules.get(
            "require_lane_confidence_full", True
        ),
        lane_floors=lane_floors,
    )

    df = pd.read_parquet(parquet_path)
    result = _final.select_portfolio(df, policy)
    team_name = cfg.get("team", {}).get("name", "DtT")
    sub_df = _final.to_submission_csv(result, team_name=team_name)

    if out_path is None:
        out_path = Path("submission_proposed.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False, lineterminator="\n")
    click.echo(
        f"[select] wrote {out_path} ({len(sub_df)} rows, status={result['status']})"
    )

    frozen_path = parquet_path.parent / "submission_official.csv"
    if frozen_path.exists():
        frozen = pd.read_csv(frozen_path)
        diff = _final.diff_against_frozen(result, frozen, team_name=team_name)
        click.echo(json.dumps({"diff_vs_frozen": diff}, indent=2))


if __name__ == "__main__":
    main()
