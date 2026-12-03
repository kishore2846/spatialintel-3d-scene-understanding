"""Unit tests for LLM spatial reasoning context serialization and SpatialAgent."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spatial_reasoning.spatial_agent import (
    SpatialAgent,
    format_scene_context,
    load_scene_graph_3d,
)


def test_format_scene_context_and_top_k() -> None:
    sg_path = REPO_ROOT / "evaluation" / "results" / "scene_001_scene_graph_3d.json"
    data = load_scene_graph_3d(str(sg_path))
    full_ctx = format_scene_context(data)
    assert "bed" in full_ctx
    assert "laptop" in full_ctx

    top2_ctx = format_scene_context(data, top_k=2)
    lines = [ln for ln in top2_ctx.strip().splitlines() if ln.startswith("- A ")]
    assert len(lines) == 2

    assert format_scene_context({"objects": []}) == "The scene is empty."


def test_spatial_agent_providers() -> None:
    sg_path = REPO_ROOT / "evaluation" / "results" / "scene_001_scene_graph_3d.json"

    agent_hf = SpatialAgent(str(sg_path), provider="huggingface")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [{"generated_text": "<s>[INST] ... [/INST] The bed is near the phone."}]
    with patch("spatial_reasoning.spatial_agent.requests.post", return_value=mock_resp):
        ans = agent_hf.query("Where is the bed?")
    assert "bed" in ans.lower()

    agent_oai = SpatialAgent(str(sg_path), provider="openai", api_key="")
    assert "API key" in agent_oai.query("Where is the bed?")
