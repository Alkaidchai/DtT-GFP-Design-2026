"""YAML configuration loader and path resolver.

Loading priority (highest wins):

    1. ``--override key=value`` flags on the CLI (handled by ``cli.py``).
    2. ``configs/local.yaml`` (gitignored), if present.
    3. The profile file passed with ``--profile`` (looked up under
       ``configs/profiles/<name>.yaml``).
    4. The base config passed with ``--config``.

Paths inside a config string are resolved as described in ``paths.py``:
relative defaults such as ``data/competition`` always resolve under the
*repository root*, never under the YAML file's directory.  A YAML key
``project_root: /some/dir`` overrides that, and ``$GFP_DESIGN_ROOT``
overrides everything.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml

from .paths import PROJECT_ROOT_TOKEN, project_root as _project_root, resolve_yaml_path

# Dotted keys in the config dict whose string values should be resolved
# to absolute Paths when the user calls ``resolve_config_paths()``.
# The leaf name (the last segment) is the dictionary key returned to
# callers.
PATH_KEYS: tuple[str, ...] = (
    "paths.competition_dir",
    "paths.out_dir",
    "paths.work_dir",
    "paths.cache_dir",
    "paths.hf_cache",
    "paths.ssm_dir",
    "paths.pdb_dir",
)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], Mapping)
            and isinstance(value, Mapping)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def load_config(
    base: Path,
    *,
    profile: str | None = None,
    local: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and merge configuration files into one dictionary."""
    base_path = Path(base).resolve()
    cfg = load_yaml(base_path)

    if profile:
        prof_path = base_path.parent / "profiles" / f"{profile}.yaml"
        if not prof_path.exists():
            raise FileNotFoundError(f"Profile not found: {prof_path}")
        cfg = _deep_merge(cfg, load_yaml(prof_path))

    if local is None:
        local_candidate = base_path.parent / "local.yaml"
        if local_candidate.exists():
            local = local_candidate
    if local is not None:
        cfg = _deep_merge(cfg, load_yaml(local))

    if overrides:
        cfg = _deep_merge(cfg, dict(overrides))

    cfg["_meta"] = {
        "base_config": str(base_path),
        "profile": profile,
        "local_config": str(local) if local else None,
    }
    return cfg


def parse_override(raw: str) -> tuple[str, Any]:
    """Parse a CLI ``--override key.subkey=value`` string.

    ``value`` is parsed as YAML so booleans, numbers, lists and quoted
    strings all work naturally.
    """
    if "=" not in raw:
        raise ValueError(f"--override expects key=value, got: {raw!r}")
    key, value = raw.split("=", 1)
    return key.strip(), yaml.safe_load(value)


def apply_dotted_overrides(
    cfg: Mapping[str, Any], items: list[tuple[str, Any]]
) -> dict[str, Any]:
    """Apply ``[(dotted_key, value), ...]`` into ``cfg`` and return a new dict."""
    out = copy.deepcopy(dict(cfg))
    for key, value in items:
        keys = key.split(".")
        cursor = out
        for k in keys[:-1]:
            cursor = cursor.setdefault(k, {})
            if not isinstance(cursor, dict):
                raise TypeError(
                    f"Cannot descend into non-mapping at {k!r} while applying {key!r}"
                )
        cursor[keys[-1]] = value
    return out


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def effective_project_root(cfg: Mapping[str, Any]) -> Path:
    """Resolve the project root that this config implies.

    Order: ``$GFP_DESIGN_ROOT`` > explicit ``project_root:`` key
    in the YAML > repository root.
    """
    explicit = cfg.get("project_root")
    return _project_root(explicit)


def resolve_config_paths(cfg: Mapping[str, Any]) -> dict[str, Path]:
    """Resolve every key listed in ``PATH_KEYS`` to an absolute Path.

    Returns a flat dict ``{leaf_key: Path}`` (for example
    ``"competition_dir"`` or ``"out_dir"``) so callers can write
    ``paths["competition_dir"]``.

    Behaviour:
        * ``${PROJECT_ROOT}`` in YAML values is substituted with the
          effective project root.
        * Other relative values are joined onto the effective project
          root (NEVER onto the directory that contains the YAML file).
        * Absolute values pass through unchanged.
    """
    root = effective_project_root(cfg)
    out: dict[str, Path] = {}
    for dotted in PATH_KEYS:
        parts = dotted.split(".")
        if len(parts) == 1:
            leaf = parts[0]
            raw = cfg.get(leaf)
        else:
            head, leaf = parts[0], parts[-1]
            section = cfg.get(head, {})
            raw = section.get(leaf) if isinstance(section, Mapping) else None
        if raw is None:
            continue
        out[leaf] = resolve_yaml_path(raw, project_root_path=root)
    return out
