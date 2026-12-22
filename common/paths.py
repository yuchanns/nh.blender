"""Shared path setup for nh.blender generators."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def default_asset_root() -> Path:
    """Resolve nh.soluna/asset when mounted as a submodule (blender/), else out/."""
    env = os.environ.get("NH_SOLUNA_ASSET")
    if env:
        return Path(env)
    sibling = REPO_ROOT.parent / "asset"
    if sibling.is_dir():
        return sibling
    return REPO_ROOT / "out" / "asset"


def setup_sys_path() -> Path:
    """Ensure all nh.blender subpackages are importable inside Blender Python."""
    for sub in ("common", "arch", "map", "foliage", "stage", "slicer", "character"):
        p = str(REPO_ROOT / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    extra = os.environ.get("XIAN8_PACKAGES")
    if extra and extra not in sys.path:
        sys.path.append(extra)
    return REPO_ROOT
