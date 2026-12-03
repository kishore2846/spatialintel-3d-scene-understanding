"""Validation, determinism, and idempotency helpers."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


class ValidationError(ValueError):
    """Raised when a serialized scene graph fails schema validation."""


def check_output_exists(path: Union[str, Path]) -> bool:
    """Return True if target file is non-empty or target directory has entries."""
    target = Path(path)
    if not target.exists():
        return False
    if target.is_dir():
        return any(target.iterdir())
    return target.stat().st_size > 0


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds for Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def validate_scene_graph_2d(
    data: Any, path: Optional[Union[str, Path]] = None
) -> None:
    """Validate the schema of scene_graph_2d.json produced by YOLOv8 detection."""
    ctx = f" ({path})" if path else ""
    if not isinstance(data, dict) or not isinstance(data.get("frames"), dict):
        raise ValidationError(f"Expected top-level 'frames' dict in 2D scene graph{ctx}.")

    for frame_name, detections in data["frames"].items():
        if not isinstance(detections, list):
            raise ValidationError(
                f"Detections for frame '{frame_name}' must be a list{ctx}."
            )
        for idx, det in enumerate(detections):
            if not isinstance(det, dict):
                raise ValidationError(
                    f"Detection {idx} in frame '{frame_name}' must be a dict{ctx}."
                )
            if "class_name" not in det or not isinstance(det["class_name"], str):
                raise ValidationError(
                    f"Missing string 'class_name' at {frame_name}[{idx}]{ctx}."
                )
            bbox = det.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                raise ValidationError(
                    f"Expected 4-element 'bbox' at {frame_name}[{idx}]{ctx}."
                )


def validate_scene_graph_3d(
    data: Any, path: Optional[Union[str, Path]] = None
) -> None:
    """Validate the schema of scene_graph_3d.json consumed by downstream phases."""
    ctx = f" ({path})" if path else ""
    if not isinstance(data, dict) or not isinstance(data.get("objects"), list):
        raise ValidationError(f"Expected top-level 'objects' list in 3D scene graph{ctx}.")

    for idx, obj in enumerate(data["objects"]):
        if not isinstance(obj, dict):
            raise ValidationError(f"Object entry {idx} must be a dict{ctx}.")
        if not isinstance(obj.get("name"), str) or not obj["name"]:
            raise ValidationError(f"Missing non-empty 'name' at objects[{idx}]{ctx}.")
        pos = obj.get("position")
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise ValidationError(
                f"Expected 3D 'position' [x, y, z] at objects[{idx}]{ctx}."
            )
        if not all(isinstance(v, (int, float)) for v in pos):
            raise ValidationError(
                f"Position coordinates must be numeric at objects[{idx}]{ctx}."
            )
        obs = obj.get("observations")
        if not isinstance(obs, int) or obs < 0:
            raise ValidationError(
                f"Expected non-negative int 'observations' at objects[{idx}]{ctx}."
            )
