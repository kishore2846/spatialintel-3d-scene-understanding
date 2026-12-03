"""Unit tests for 2D scene graph relations and 3D topology visualization."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scene_graph.graph_visualizer import generate_topology_graph
from scene_graph.scene_graph_core import SceneGraph, SceneObject


def test_2d_scene_graph_spatial_relations() -> None:
    sg = SceneGraph()
    sg.add_object(SceneObject(obj_id="obj_1", label="cup", bbox=(10, 10, 50, 50), confidence=0.9))
    sg.add_object(SceneObject(obj_id="obj_2", label="laptop", bbox=(80, 100, 180, 200), confidence=0.85))
    sg.compute_spatial_relations(near_threshold=200.0, vertical_tolerance=20.0)

    rels = {(r["subj"], r["rel"], r["obj"]) for r in sg.relations}
    assert ("obj_1", "left_of", "obj_2") in rels
    assert ("obj_1", "above", "obj_2") in rels
    assert ("obj_1", "near", "obj_2") in rels
    assert ("obj_2", "right_of", "obj_1") in rels
    assert ("obj_2", "below", "obj_1") in rels


def test_topology_graph_from_preserved_scene_001(tmp_path: Path) -> None:
    scene_json = REPO_ROOT / "evaluation" / "results" / "scene_001_scene_graph_3d.json"
    out_png = tmp_path / "topology.png"
    generate_topology_graph(str(scene_json), str(out_png))
    assert out_png.exists()
    assert out_png.stat().st_size > 0
