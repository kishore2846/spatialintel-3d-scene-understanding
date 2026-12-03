"""Unit tests for reconstructed src/utils/ shared modules."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.camera_utils import parse_transform_frames, rays_from_pixels
from utils.config_loader import load_config
from utils.io_helpers import ensure_dir, glob_images, load_json, save_json
from utils.subprocess_runner import build_nerf_runner
from utils.validators import (
    ValidationError,
    check_output_exists,
    validate_scene_graph_2d,
    validate_scene_graph_3d,
)


def test_io_helpers_and_glob_sorting(tmp_path: Path) -> None:
    out_dir = ensure_dir(tmp_path / "imgs")
    for name in ["frame_00010.jpg", "frame_00002.png", "notes.txt", "frame_00001.jpeg"]:
        (out_dir / name).write_bytes(b"data")

    found = [p.name for p in glob_images(out_dir)]
    assert found == ["frame_00001.jpeg", "frame_00002.png", "frame_00010.jpg"]

    payload = {"ok": True, "count": 3}
    json_path = save_json(payload, tmp_path / "nested" / "data.json")
    assert load_json(json_path) == payload
    assert check_output_exists(json_path) is True
    assert check_output_exists(tmp_path / "missing.json") is False


def test_scene_graph_validators() -> None:
    valid_2d = {
        "frames": {
            "frame_00000.jpg": [
                {"class_name": "chair", "bbox": [10.0, 20.0, 50.0, 80.0]}
            ]
        }
    }
    validate_scene_graph_2d(valid_2d)

    with pytest.raises(ValidationError):
        validate_scene_graph_2d({"not_frames": {}})

    valid_3d = {
        "objects": [
            {"name": "chair", "position": [1.0, -0.5, 2.0], "observations": 4}
        ]
    }
    validate_scene_graph_3d(valid_3d)

    with pytest.raises(ValidationError):
        validate_scene_graph_3d({"objects": [{"name": "chair", "position": [1.0, 2.0], "observations": 1}]})


def test_camera_utils_rays_and_transforms() -> None:
    transforms = {
        "frames": [
            {
                "file_path": "./images/frame_00000.jpg",
                "transform_matrix": np.eye(4).tolist(),
            }
        ]
    }
    parsed = parse_transform_frames(transforms)
    assert "frame_00000.jpg" in parsed

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 3] = [1.0, 2.0, 3.0]
    origins, dirs = rays_from_pixels(
        u=np.array([500.0, 600.0]),
        v=np.array([500.0, 500.0]),
        fl_x=1000.0,
        fl_y=1000.0,
        cx=500.0,
        cy=500.0,
        c2w=c2w,
    )
    assert origins.shape == (2, 3)
    assert np.allclose(origins[0], [1.0, 2.0, 3.0])
    assert np.allclose(dirs[0], [0.0, 0.0, 1.0])
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)


def test_config_loader_and_nerf_runner() -> None:
    cfg = load_config()
    assert "pipeline" in cfg
    assert cfg["phase2"]["camera_model"] == "PINHOLE"

    runner = build_nerf_runner("from nerfstudio.scripts.eval import entrypoint", include_mediapy=True)
    assert "weights_only" in runner
    assert "mediapy" in runner
    assert "entrypoint()" in runner
