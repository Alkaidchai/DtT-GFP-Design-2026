"""Path resolution helpers.

Resolution rules (binding):

    1. ``Path.is_absolute()``           -> returned unchanged.
    2. Path passed via CLI, relative    -> resolved against
       ``Path.cwd()`` (i.e. the directory the user is invoking from).
    3. Path read from a YAML file that
       starts with ``${PROJECT_ROOT}``  -> the literal token is replaced
       by the repository root, then the result is treated as absolute.
    4. Any other relative path read
       from a YAML file (a "default"
       path such as ``data/competition``
       or ``results``)                  -> resolved against the
       *repository root*, never against the directory containing the
       YAML file.
    5. A YAML file may set ``project_root: /some/dir`` explicitly; that
       override takes precedence over the repository root.
    6. ``$GFP_DESIGN_ROOT`` env var, if set, overrides everything above.

The repository root is detected as the directory that contains the
``gfp_design/`` package, i.e. the parent of the directory containing
this file.  Concretely, this file lives at
``<repo>/gfp_design/paths.py``, so::

    repository_root() == Path(__file__).resolve().parents[1]

This module has no knowledge of the CWD that the YAML *file* itself
sits in; resolution is always relative to the repository root (or an
explicit override), never relative to ``configs/``.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository-root detection
# ---------------------------------------------------------------------------

# ``paths.py`` lives at  <repo>/gfp_design/paths.py
# parents[0] = <repo>/gfp_design
# parents[1] = <repo>
_REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]

#: Token recognised inside YAML strings; substituted with the repo root.
PROJECT_ROOT_TOKEN = "${PROJECT_ROOT}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def repository_root() -> Path:
    """Return the directory that contains the ``gfp_design/`` package."""
    return _REPOSITORY_ROOT


def project_root(explicit: str | os.PathLike | None = None) -> Path:
    """Return the effective project root.

    Resolution order:
        1. ``$GFP_DESIGN_ROOT`` environment variable, if set.
        2. ``explicit`` argument (e.g. ``project_root:`` from YAML).
        3. The repository root (``repository_root()``).
    """
    env = os.environ.get("GFP_DESIGN_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    return repository_root()


def resolve_yaml_path(
    raw: str | os.PathLike, *, project_root_path: Path
) -> Path:
    """Resolve a path string *as read from a YAML config file*.

    See module docstring rules (3) and (4): a leading ``${PROJECT_ROOT}``
    is substituted, then any remaining relative path is joined onto
    ``project_root_path``.
    """
    text = str(raw)
    if text.startswith(PROJECT_ROOT_TOKEN):
        tail = text[len(PROJECT_ROOT_TOKEN):].lstrip("/\\")
        return (Path(project_root_path) / tail).resolve()
    p = Path(text).expanduser()
    if p.is_absolute():
        return p
    return (Path(project_root_path) / p).resolve()


def resolve_cli_path(raw: str | os.PathLike) -> Path:
    """Resolve a path string given on the command line.

    Absolute paths pass through; relative paths are anchored at
    ``Path.cwd()`` (the directory the user invoked ``gfp-design`` from).
    """
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    return (Path.cwd() / p).resolve()


# ---------------------------------------------------------------------------
# Legacy alias kept so older callers still work in tests.
# ---------------------------------------------------------------------------

def resolve(path: str | os.PathLike, *, root: Path) -> Path:
    """Resolve ``path`` relative to ``root`` (absolute paths pass through)."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (Path(root) / p).resolve()

# ---------------------------------------------------------------------------
# A12 convenience: resolve a default YAML-style relative path under the
# effective project root (used by the path-resolution unit tests).
# ---------------------------------------------------------------------------

def resolve_default(raw: str | os.PathLike) -> Path:
    """Resolve ``raw`` exactly as a default YAML path would resolve.

    No ``project_root:`` YAML override is consulted here. Resolution
    order:
        1. ``$GFP_DESIGN_ROOT`` env var, if set.
        2. ``repository_root()``.
    Absolute inputs and ``${PROJECT_ROOT}`` tokens are honoured.
    """
    return resolve_yaml_path(raw, project_root_path=project_root())
