"""Path-resolution contract tests.

User-mandated invariants (Amendment, Session 6 final):

    * Relative paths in `configs/default.yaml` and `configs/local.example.yaml`
      resolve under the REPOSITORY ROOT (the directory that contains the
      ``gfp_design/`` package), NEVER under ``configs/``.
    * ``data/competition`` -> ``<repo>/data/competition``
                          -> NOT ``<repo>/configs/data/competition``.
    * ``${PROJECT_ROOT}`` token is substituted with the effective root.
    * CLI absolute paths pass through; CLI relative paths resolve
      against the current working directory.
    * ``project_root:`` in the YAML overrides the repo root.
    * ``$GFP_DESIGN_ROOT`` env var overrides everything above.

This file is the binding regression for those rules.  If any one of
them changes, this test must change with it.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from gfp_design import config as _config
from gfp_design import paths as _paths

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_CFG = CONFIGS_DIR / "default.yaml"
EXAMPLE_LOCAL_CFG = CONFIGS_DIR / "local.example.yaml"


def test_repository_root_is_parent_of_gfp_design():
    """The repository root must contain the ``gfp_design/`` package."""
    assert _paths.repository_root() == REPO_ROOT
    assert (_paths.repository_root() / "gfp_design" / "__init__.py").exists()


def test_default_yaml_paths_resolve_under_repo_root(monkeypatch):
    """``configs/default.yaml`` must resolve under the repo root."""
    # Make absolutely sure $GFP_DESIGN_ROOT cannot leak into this test.
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)

    cfg = _config.load_yaml(DEFAULT_CFG)
    resolved = _config.resolve_config_paths(cfg)

    expected = {
        "competition_dir": REPO_ROOT / "data" / "competition",
        "out_dir": REPO_ROOT / "results",
        "cache_dir": REPO_ROOT / ".cache",
        "hf_cache": REPO_ROOT / ".hf_cache",
        "ssm_dir": REPO_ROOT / "data" / "competition" / "ssm",
        "pdb_dir": REPO_ROOT / "data" / "competition" / "pdbs",
    }
    for leaf, want in expected.items():
        assert resolved[leaf] == want, (
            f"{leaf}: got {resolved[leaf]}, want {want}"
        )


def test_default_yaml_paths_never_under_configs_dir(monkeypatch):
    """No resolved default path may sit inside the configs/ directory."""
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    cfg = _config.load_yaml(DEFAULT_CFG)
    resolved = _config.resolve_config_paths(cfg)
    for leaf, value in resolved.items():
        assert CONFIGS_DIR not in value.parents, (
            f"{leaf} resolved under configs/: {value}"
        )


def test_local_example_paths_resolve_under_repo_root(monkeypatch):
    """``configs/local.example.yaml`` must resolve under the repo root."""
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    cfg = _config.load_yaml(EXAMPLE_LOCAL_CFG)
    resolved = _config.resolve_config_paths(cfg)
    for leaf in ("competition_dir", "out_dir", "cache_dir", "hf_cache"):
        path = resolved[leaf]
        assert path.is_relative_to(REPO_ROOT), (
            f"{leaf} not under repo root: {path}"
        )
        assert CONFIGS_DIR not in path.parents, (
            f"{leaf} resolved under configs/: {path}"
        )


def test_absolute_path_passes_through(monkeypatch, tmp_path):
    """An absolute YAML value must pass through verbatim."""
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    cfg = {"paths": {"out_dir": str(tmp_path / "alpha")}}
    resolved = _config.resolve_config_paths(cfg)
    assert resolved["out_dir"] == (tmp_path / "alpha").resolve()


def test_project_root_token_substitution(monkeypatch, tmp_path):
    """``${PROJECT_ROOT}`` must be substituted with the effective root."""
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    cfg = {
        "project_root": str(tmp_path),
        "paths": {"out_dir": "${PROJECT_ROOT}/sub/results"},
    }
    resolved = _config.resolve_config_paths(cfg)
    assert resolved["out_dir"] == (tmp_path / "sub" / "results").resolve()


def test_explicit_project_root_overrides_repo_root(monkeypatch, tmp_path):
    """A YAML-level ``project_root`` key must override the repo root."""
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    cfg = {
        "project_root": str(tmp_path),
        "paths": {"competition_dir": "data/competition"},
    }
    resolved = _config.resolve_config_paths(cfg)
    assert resolved["competition_dir"] == (
        tmp_path / "data" / "competition"
    ).resolve()


def test_env_var_overrides_everything(monkeypatch, tmp_path):
    """``$GFP_DESIGN_ROOT`` must beat the YAML ``project_root`` key."""
    monkeypatch.setenv("GFP_DESIGN_ROOT", str(tmp_path / "from_env"))
    cfg = {
        "project_root": str(tmp_path / "from_yaml"),
        "paths": {"out_dir": "results"},
    }
    resolved = _config.resolve_config_paths(cfg)
    assert resolved["out_dir"] == (
        tmp_path / "from_env" / "results"
    ).resolve()


def test_cli_relative_path_anchors_at_cwd(monkeypatch, tmp_path):
    """A relative CLI path must resolve against ``Path.cwd()``."""
    monkeypatch.chdir(tmp_path)
    got = _paths.resolve_cli_path("./scratch/out")
    assert got == (tmp_path / "scratch" / "out").resolve()


def test_cli_absolute_path_passes_through(tmp_path):
    abs_path = tmp_path / "absolute_target"
    got = _paths.resolve_cli_path(str(abs_path))
    assert got == abs_path.resolve()

# ---------------------------------------------------------------------------
# A12 (binding amendment): verbatim contract tests.
# ---------------------------------------------------------------------------


def test_a12_resolve_default_competition_dir(monkeypatch):
    """A12 mandated assertion (verbatim from the amendment)."""
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    assert _paths.resolve_default("data/competition") == REPO_ROOT / "data" / "competition"


def test_a12_default_yaml_includes_work_dir(monkeypatch):
    """A12 names ``work`` among the default paths -- check it is wired up."""
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    cfg = _config.load_yaml(DEFAULT_CFG)
    resolved = _config.resolve_config_paths(cfg)
    assert resolved["work_dir"] == REPO_ROOT / "work"
    assert CONFIGS_DIR not in resolved["work_dir"].parents


def test_a12_local_example_yaml_includes_work_dir(monkeypatch):
    monkeypatch.delenv("GFP_DESIGN_ROOT", raising=False)
    cfg = _config.load_yaml(EXAMPLE_LOCAL_CFG)
    resolved = _config.resolve_config_paths(cfg)
    assert resolved["work_dir"] == REPO_ROOT / "work"


def test_a12_env_var_overrides_resolve_default(monkeypatch, tmp_path):
    """``$GFP_DESIGN_ROOT`` must beat the repository root even for resolve_default."""
    monkeypatch.setenv("GFP_DESIGN_ROOT", str(tmp_path))
    assert _paths.resolve_default("data/competition") == (
        tmp_path / "data" / "competition"
    ).resolve()


def test_a12_absolute_path_passes_through_resolve_default(tmp_path):
    abs_path = tmp_path / "elsewhere" / "competition"
    assert _paths.resolve_default(str(abs_path)) == abs_path.resolve()
