"""Unit tests for 3D ray-projection semantic lifting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from semantic_mapping.ray_projection import run_ray_projection


def test_ray_projection_produces_valid_3d_scene_graph(tmp_path: Path) -> None:
    sam_graph = {
        "frames": {
            "frame_00000.jpg": [
                {"class_name": "chair", "bbox": [450.0, 450.0, 550.0, 550.0]},
                {"class_name": "laptop", "bbox": [100.0, 200.0, 200.0, 300.0]},
            ],
            "frame_00001.jpg": [
                {"class_name": "chair", "bbox": [460.0, 440.0, 540.0, 560.0]},
            ],
        }
    }
    transforms = {
        "fl_x": 1000.0,
        "fl_y": 1000.0,
        "cx": 500.0,
        "cy": 500.0,
        "frames": [
            {"file_path": "./images/frame_00000.jpg", "transform_matrix": np.eye(4).tolist()},
            {"file_path": "./images/frame_00001.jpg", "transform_matrix": np.eye(4).tolist()},
        ],
    }

    sam_path = tmp_path / "scene_graph_sam.json"
    tf_path = tmp_path / "transforms.json"
    out_dir = tmp_path / "semantic_3d"
    sam_path.write_text(json.dumps(sam_graph), encoding="utf-8")
    tf_path.write_text(json.dumps(transforms), encoding="utf-8")

    run_ray_projection(str(sam_path), str(tf_path), str(out_dir))
    out_json = out_dir / "scene_graph_3d.json"
    assert out_json.exists()

    result = json.loads(out_json.read_text(encoding="utf-8"))
    by_name = {obj["name"]: obj for obj in result["objects"]}
    assert set(by_name.keys()) == {"chair", "laptop"}
    assert by_name["chair"]["observations"] == 2
    assert by_name["laptop"]["observations"] == 1
    assert len(by_name["chair"]["position"]) == 3
