"""YAML configuration loader for SPATIALINTEL."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load pipeline YAML config from explicit path, configs/config.yaml, or config.yaml."""
    if config_path is not None:
        target = Path(config_path)
    else:
        repo_root = Path(__file__).resolve().parent.parent.parent
        candidates = [
            repo_root / "configs" / "config.yaml",
            repo_root / "config.yaml",
        ]
        target = next((c for c in candidates if c.exists()), candidates[0])

    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")

    with open(target, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data
