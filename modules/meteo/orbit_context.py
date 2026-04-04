"""Resolve ``current_result`` / orbit folder from ``in.json`` + ``config/config.json``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from modules.meteo.paths import repo_root


def load_in_json(repo: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(flat_for_compat, raw_nested)`` from repo ``in.json``."""
    repo = repo or repo_root()
    p = repo / "in.json"
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)
    flat = _flatten_in_json_like_flow(raw)
    return flat, raw


def _flatten_in_json_like_flow(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Minimal flatten for PROJECT_NAME (same keys as ``flow._flatten_in_json``)."""
    if not any(k in cfg for k in ("project", "search", "snap", "stamps")):
        return cfg
    flat: Dict[str, Any] = {}
    proj = cfg.get("project") or {}
    flat["PROJECT_NAME"] = proj.get("name", "default")
    stamps = cfg.get("stamps") or {}
    flat["RESULT_FOLDER"] = stamps.get("result_folder", "")
    return flat


def get_orbit_and_current_result(
    project_name: Optional[str] = None,
    repo: Optional[Path] = None,
) -> Tuple[Path, Path, str]:
    """
    Returns
    -------
    orbit_root
        e.g. ``.../results/INSAR_*_v1`` (no trailing ``/process``).
    process_dir
        ``orbit_root / "process"``.
    project_name
        Resolved project name from ``in.json`` / arg.
    """
    repo = repo or repo_root()
    flat, _ = load_in_json(repo)
    if project_name is None:
        project_name = str(flat.get("PROJECT_NAME", "default"))

    cfg_path = repo / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Missing {cfg_path}. Open project config or copy template so processing_parameters.current_result is set."
        )

    from config.parser import ConfigParser

    cp = ConfigParser(str(cfg_path))
    project_config = cp.get_project_config(project_name)
    cr = project_config.get("processing_parameters", {}).get("current_result")
    if not cr:
        raise ValueError(f"No processing_parameters.current_result for project {project_name!r} in config.json")

    cr = str(cr).replace("\\", "/").rstrip("/")
    if cr.endswith("/process"):
        orbit_root = Path(cr[: -len("/process")])
    else:
        orbit_root = Path(cr)
    if not orbit_root.is_absolute():
        orbit_root = (repo / orbit_root).resolve()

    process_dir = orbit_root / "process"
    return orbit_root.resolve(), process_dir.resolve(), project_name


def _base_project_name(project_name: str) -> str:
    """Strip ``_DESC`` / ``_ASC`` suffix so ``maychai_DESC`` → ``maychai``."""
    p = str(project_name).strip()
    if p.endswith("_DESC"):
        return p[:-5]
    if p.endswith("_ASC"):
        return p[:-4]
    return p


def get_orbit_root_for_direction(
    project_name: str,
    direction: str,
    repo: Optional[Path] = None,
) -> tuple[Path, str]:
    """
    Orbit folder (``current_result``) for the DESC or ASC StaMPS stack.

    For unified names like ``maychai``, reads ``maychai_DESC`` / ``maychai_ASC`` from
    ``config.json`` — each stack has its own ``raw/rslc`` dates.

    Returns
    -------
    orbit_root
        Resolved ``.../results/INSAR_*`` (no ``/process``).
    cfg_key
        Config key used (e.g. ``maychai_ASC``).
    """
    repo = repo or repo_root()
    base = _base_project_name(project_name)

    d = str(direction).strip().upper()
    if "ASC" in d:
        cfg_key = f"{base}_ASC"
    else:
        cfg_key = f"{base}_DESC"

    cfg_path = repo / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Missing {cfg_path} for get_orbit_root_for_direction({project_name!r}, {direction!r})."
        )

    from config.parser import ConfigParser

    cp = ConfigParser(str(cfg_path))
    projects = cp.config.get("projects") or {}
    if cfg_key not in projects:
        orbit_root, _, _ = get_orbit_and_current_result(project_name=project_name, repo=repo)
        return orbit_root.resolve(), cfg_key

    project_config = projects[cfg_key]
    cr = project_config.get("processing_parameters", {}).get("current_result")
    if not cr:
        raise ValueError(
            f"No processing_parameters.current_result for project {cfg_key!r} in config.json"
        )

    cr = str(cr).replace("\\", "/").rstrip("/")
    if cr.endswith("/process"):
        orbit_root = Path(cr[: -len("/process")])
    else:
        orbit_root = Path(cr)
    if not orbit_root.is_absolute():
        orbit_root = (repo / orbit_root).resolve()

    return orbit_root.resolve(), cfg_key
