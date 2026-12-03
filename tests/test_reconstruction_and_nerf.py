"""Unit tests for COLMAP, Nerfstudio, and evaluation CLI wrappers (mocked subprocesses)."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.evaluate_nerf import _print_metrics, evaluate_nerf
from evaluation.export_mesh import export_3d_mesh
from evaluation.render_video import export_video
from nerf.run_nerf import find_existing_checkpoint, resolve_colmap_model_dir
from reconstruction.run_colmap import run_colmap


def test_run_colmap_invokes_expected_stages(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    workspace = tmp_path / "colmap"
    images_dir.mkdir()
    (images_dir / "frame_00000.jpg").write_bytes(b"img")

    recorded_cmds = []

    def fake_run_cmd(cmd, desc, env=None, cwd=None):
        recorded_cmds.append((desc, cmd))
        if desc == "Sparse Reconstruction":
            (workspace / "sparse" / "0").mkdir(parents=True, exist_ok=True)

    with (
        patch("reconstruction.run_colmap.find_executable", return_value="colmap"),
        patch("reconstruction.run_colmap.run_cmd", side_effect=fake_run_cmd),
    ):
        run_colmap(str(images_dir), str(workspace), force_recompute=True)

    assert [c[0] for c in recorded_cmds] == [
        "Feature Extraction",
        "Feature Matching",
        "Sparse Reconstruction",
        "Image Undistortion",
    ]
    assert "PINHOLE" in recorded_cmds[0][1]


def test_run_colmap_missing_executable_exits(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "frame_00000.jpg").write_bytes(b"img")

    with patch("reconstruction.run_colmap.find_executable", side_effect=FileNotFoundError("no colmap")):
        with pytest.raises(SystemExit):
            run_colmap(str(images_dir), str(tmp_path / "colmap"))


def test_nerf_helpers_and_evaluation_wrappers(tmp_path: Path) -> None:
    ns_ws = tmp_path / "ns"
    cfg_file = ns_ws / "nerfacto" / "2026-01-01_000000" / "config.yml"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text("method: nerfacto\n", encoding="utf-8")

    assert find_existing_checkpoint(ns_ws, "nerfacto") == cfg_file
    assert find_existing_checkpoint(ns_ws, "splatfacto") is None

    colmap_undist = tmp_path / "colmap" / "undistorted"
    (colmap_undist / "sparse").mkdir(parents=True)
    assert resolve_colmap_model_dir(colmap_undist) == colmap_undist / "sparse"

    # Verify evaluation wrapper parses real recorded metrics JSON cleanly
    metrics_json = REPO_ROOT / "evaluation" / "metrics" / "scene_001_nerfacto_metrics.json"
    _print_metrics(metrics_json)

    invoked = []
    with (
        patch("evaluation.evaluate_nerf.run_cmd", side_effect=lambda cmd, desc: invoked.append(desc)),
        patch("evaluation.export_mesh.run_cmd", side_effect=lambda cmd, desc: invoked.append(desc)),
        patch("evaluation.render_video.run_cmd", side_effect=lambda cmd, desc: invoked.append(desc)),
    ):
        evaluate_nerf(str(cfg_file), str(tmp_path / "eval_out"), force_recompute=True)
        export_3d_mesh(str(cfg_file), str(tmp_path / "mesh_out"), method="tsdf", force_recompute=True)
        export_video(str(cfg_file), str(tmp_path / "render.mp4"), trajectory_type="interpolate", force_recompute=True)

    assert invoked == ["NeRF Evaluation", "3D Mesh Export (tsdf)", "Video Rendering"]
