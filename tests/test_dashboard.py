"""Integration tests for Streamlit dashboard startup and Plotly 3D figure generation."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_streamlit_dashboard_boots_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20).run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 4


def test_load_plotly_pcd_from_scene_001() -> None:
    import app

    sg_path = REPO_ROOT / "evaluation" / "results" / "scene_001_scene_graph_3d.json"
    fig = app.load_plotly_pcd(str(sg_path))
    assert fig is not None
    # 9 classes -> 2 traces each (scatter points + text label)
    assert len(fig.data) == 18
