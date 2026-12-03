"""Filesystem and JSON I/O helpers shared across pipeline stages."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Union

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create a directory (and parents) if missing and return its Path."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def glob_images(directory: Union[str, Path]) -> List[Path]:
    """Return deterministically sorted image file paths inside a directory."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return []
    images = [
        p
        for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda p: p.name)


def load_json(path: Union[str, Path]) -> Any:
    """Load and parse a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> Path:
    """Serialize data as UTF-8 JSON, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
    return out_path
