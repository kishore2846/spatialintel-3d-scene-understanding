"""Streamlit presentation dashboard for SPATIALINTEL."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

# --- shared utils ---
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spatial_reasoning.spatial_agent import (
    SpatialAgent,
    format_scene_context,
    load_scene_graph_3d,
)
from utils.config_loader import load_config
from utils.logger import get_logger
from utils.subprocess_runner import build_nerf_runner
from utils.validators import ValidationError, validate_scene_graph_3d

logger = get_logger("app")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Spatial Intelligence Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
try:
    _APP_CFG = load_config()
except FileNotFoundError:
    _APP_CFG = {}

_VIS_CFG = _APP_CFG.get("visualization", {})
_LLM_CFG = _APP_CFG.get("phase5", {})

BASE_DIR = Path(_APP_CFG.get("pipeline", {}).get("output_base", "outputs"))
DEFAULT_SCENE_GRAPH_PATH = Path("data/scenes/scene_001/semantic_3d/scene_graph_3d.json")
FALLBACK_SCENE_GRAPH_PATH = Path("evaluation/results/scene_001_scene_graph_3d.json")
SCENE_GRAPH_PATH = (
    DEFAULT_SCENE_GRAPH_PATH if DEFAULT_SCENE_GRAPH_PATH.exists() else FALLBACK_SCENE_GRAPH_PATH
)
TOPOLOGY_GRAPH_PATH = BASE_DIR / "topology_graph.png"
PCD_PATH = BASE_DIR / "semantic_pcd.ply"
VIDEO_PATH = BASE_DIR / "scene_001_final_render_interpolate.mp4"
MESH_PATH = BASE_DIR / "mesh" / "tsdf_mesh.ply"
NERF_OUTPUT_ROOT = BASE_DIR / "nerfstudio"
MAX_POINTS = int(_VIS_CFG.get("max_points", 50_000))
TOP_K_OBJECTS = int(_LLM_CFG.get("top_k_objects", 50))


def find_latest_nerf_config(root: Path = NERF_OUTPUT_ROOT) -> Optional[Path]:
    """Locate the most recent Nerfstudio config.yml under outputs/nerfstudio/."""
    if not root.exists():
        return None
    configs = sorted(root.rglob("config.yml"))
    return configs[-1] if configs else None


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_load_scene_graph(path: str) -> dict:
    """Parse + validate scene_graph_3d.json once; cached across all reruns."""
    data = load_scene_graph_3d(path)
    try:
        validate_scene_graph_3d(data, path=path)
    except ValidationError as e:
        st.warning(f"Scene graph schema warning: {e}")
    return data


@st.cache_resource(show_spinner=False)
def cached_agent(
    scene_graph_path: str, provider: str, api_key: str
) -> Optional[SpatialAgent]:
    """Initialise SpatialAgent once per session/provider combination."""
    if not Path(scene_graph_path).exists():
        return None
    try:
        return SpatialAgent(
            scene_graph_path, provider=provider, api_key=api_key, top_k=TOP_K_OBJECTS
        )
    except Exception as e:
        logger.warning(f"Could not init SpatialAgent: {e}")
        return None


@st.cache_data(show_spinner=False)
def load_plotly_pcd(scene_graph_file: str) -> Optional[go.Figure]:
    """
    Reconstructs a browser-friendly semantic sphere visualisation.
    Downsampled to MAX_POINTS to prevent WebGL OOM.
    """
    data = cached_load_scene_graph(scene_graph_file)

    objects = data.get("objects", [])
    if not objects:
        return None

    traces = []
    np.random.seed(42)
    pts_per_obj = max(50, MAX_POINTS // len(objects))

    for obj in objects:
        name = obj["name"]
        centroid = np.array(obj["position"])
        obs_count = obj["observations"]
        color = "rgb({},{},{})".format(*np.random.randint(50, 255, 3))
        num_points = min(pts_per_obj, 200 + (obs_count * 20))
        radius = min(1.0, 0.2 + (np.log1p(obs_count) * 0.1))

        phi = np.random.uniform(0, 2 * np.pi, num_points)
        costheta = np.random.uniform(-1, 1, num_points)
        u = np.random.uniform(0, 1, num_points)
        theta = np.arccos(costheta)
        r = radius * np.cbrt(u)

        x = centroid[0] + r * np.sin(theta) * np.cos(phi)
        y = centroid[1] + r * np.sin(theta) * np.sin(phi)
        z = centroid[2] + r * np.cos(theta)

        traces.append(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                marker=dict(size=2, color=color, opacity=0.8),
                name=f"{name} (Obs: {obs_count})",
            )
        )
        traces.append(
            go.Scatter3d(
                x=[centroid[0]],
                y=[centroid[1]],
                z=[centroid[2] + radius + 0.1],
                mode="text",
                text=[name],
                textposition="top center",
                textfont=dict(size=14, color="white"),
                showlegend=False,
            )
        )

    layout = go.Layout(
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            xaxis_title="X Axis",
            yaxis_title="Y Axis",
            zaxis_title="Depth (Z)",
            bgcolor="rgb(20, 24, 30)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(x=0, y=1, font=dict(color="white")),
    )
    return go.Figure(data=traces, layout=layout)


# ---------------------------------------------------------------------------
# Viewer lifecycle
# ---------------------------------------------------------------------------

def _kill_viewer() -> None:
    proc = st.session_state.get("viewer_proc")
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        del st.session_state["viewer_proc"]


def start_nerf_viewer(config_path: Path) -> None:
    proc = st.session_state.get("viewer_proc")
    if proc is not None and proc.poll() is not None:
        del st.session_state["viewer_proc"]

    if "viewer_proc" not in st.session_state:
        env = os.environ.copy()
        env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "0"

        runner = build_nerf_runner(
            "from nerfstudio.scripts.viewer.run_viewer import entrypoint",
            include_mediapy=False,
        )
        runner = runner.replace(
            "sys.argv=sys.argv[1:]; entrypoint()",
            (
                "sys.argv=['ns-viewer', "
                f"'--load-config', {config_path.as_posix()!r}, "
                "'--viewer.websocket-port', '7007']; "
                "entrypoint()"
            ),
        )

        proc = subprocess.Popen([sys.executable, "-c", runner], env=env)
        st.session_state.viewer_proc = proc

        progress_text = "Booting PyTorch Neural Engine. Please wait..."
        my_bar = st.progress(0, text=progress_text)
        for pct in range(100):
            time.sleep(0.15)
            my_bar.progress(pct + 1, text=progress_text)
        my_bar.empty()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🌌 Spatial Intelligence Dashboard")
st.markdown(
    "End-to-end Monocular Video 3D Scene Analysis platform spanning COLMAP SfM, "
    "Nerfstudio reconstruction, YOLOv8 + SAM perception, 3D ray-projection semantic "
    "lifting, and LLM-based spatial reasoning."
)

latest_nerf_cfg = find_latest_nerf_config()

with st.sidebar:
    st.header("⚙️ Pipeline Controls")
    st.markdown("**Active Scene:** `scene_001`")
    provider = st.selectbox(
        "LLM Reasoning Provider",
        ("Gemini", "OpenAI", "HuggingFace (Free)"),
    )
    default_env_key = (
        os.getenv("GEMINI_API_KEY", "")
        if provider == "Gemini"
        else os.getenv("OPENAI_API_KEY", "")
    )
    api_key = st.text_input(
        "Enter API Key (from GEMINI_API_KEY / OPENAI_API_KEY or paste here)",
        type="password",
        value=default_env_key,
    )
    st.markdown("---")
    st.markdown("### Artifact Status")
    st.write(f"{'✅' if latest_nerf_cfg else '⚪'} NeRF Checkpoint (`config.yml`)")
    st.write(f"{'✅' if SCENE_GRAPH_PATH.exists() else '⚪'} 3D Scene Graph (`scene_graph_3d.json`)")
    st.write(f"{'✅' if TOPOLOGY_GRAPH_PATH.exists() else '⚪'} Topology Graph (`topology_graph.png`)")
    st.write(f"{'✅' if MESH_PATH.exists() else '⚪'} TSDF Mesh (`tsdf_mesh.ply`)")

tab1, tab2, tab3, tab4 = st.tabs([
    "🧩 3D Semantic Point Cloud",
    "🕸️ Topological Network Layout",
    "💬 LLM Spatial Chat Agent",
    "🔭 Interactive NeRF Viewer",
])

# --- Tab 1 ---
with tab1:
    st.header("Interactive 3D Semantic Scene")
    st.markdown(
        "Pan, zoom, and orbit the 3D semantic centroids (sphere radius scales logarithmically "
        "with multi-view observation count)."
    )
    with st.spinner("Rendering Browser-Friendly 3D Visualizer..."):
        if SCENE_GRAPH_PATH.exists():
            fig = load_plotly_pcd(str(SCENE_GRAPH_PATH))
            if fig:
                st.plotly_chart(fig, width="stretch", height=600)
            else:
                st.info("No objects detected in the scene graph to render.")
        else:
            st.error(
                f"Scene graph not found at {SCENE_GRAPH_PATH}. "
                "Ensure semantic lifting has run."
            )

    st.markdown("---")
    st.subheader("360° NeRF Rendering (Interpolated Trajectory)")
    if VIDEO_PATH.exists():
        st.video(str(VIDEO_PATH))
    else:
        st.info("Rendered trajectory video (`scene_001_final_render_interpolate.mp4`) not found in `outputs/`.")

    st.markdown("---")
    st.subheader("Download Dense 3D Mesh")
    st.markdown("Exported **TSDF 3D Mesh** from the trained Neural Radiance Field.")
    if MESH_PATH.exists():
        with open(MESH_PATH, "rb") as file:
            st.download_button(
                label="📦 Download 3D Mesh (.ply format)",
                data=file,
                file_name="tsdf_mesh.ply",
                mime="application/octet-stream",
                width="stretch",
            )
    else:
        st.info("3D Mesh not found. Run `src/evaluation/export_mesh.py` to generate it.")

# --- Tab 2 ---
with tab2:
    st.header("Topological Inference Map")
    st.markdown(
        "2D Kamada-Kawai projection of the 3D Scene Graph demonstrating pairwise "
        "Euclidean object proximities (edge labels show distances in scene units)."
    )
    if TOPOLOGY_GRAPH_PATH.exists():
        img = Image.open(TOPOLOGY_GRAPH_PATH)
        st.image(img, width="stretch")
    else:
        st.warning(
            f"Topology map {TOPOLOGY_GRAPH_PATH} not found. "
            "Run `python src/scene_graph/graph_visualizer.py` first."
        )

# --- Tab 3 ---
with tab3:
    st.header(f"💬 Chat with the Environment ({provider})")
    st.markdown("Ask spatial reasoning questions grounded in the 3D scene graph.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Where is the bed located relative to the laptop?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner(f"Analyzing Spatial Geometry via {provider}..."):
                if not SCENE_GRAPH_PATH.exists():
                    st.error("Scene Graph Missing.")
                    st.stop()

                provider_key = (
                    "gemini"
                    if provider == "Gemini"
                    else ("openai" if provider == "OpenAI" else "huggingface")
                )
                agent = cached_agent(str(SCENE_GRAPH_PATH), provider_key, api_key)
                if agent is None:
                    response = "Error: Failed to initialize SpatialAgent for the active scene graph."
                else:
                    response = agent.query(prompt)

                st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})

# --- Tab 4 ---
with tab4:
    st.header("🔭 Interactive NeRF Web Viewer")
    st.markdown("Launch the GPU-accelerated Nerfstudio viewer (`ns-viewer` on port 7007).")

    if latest_nerf_cfg is None:
        st.info(
            "No trained Nerfstudio `config.yml` found under `outputs/nerfstudio/`. "
            "Run `src/nerf/run_nerf.py --train` first."
        )
    else:
        st.caption(f"Detected checkpoint config: `{latest_nerf_cfg}`")

    col1, col2, _ = st.columns([1, 1, 4])
    with col1:
        if st.button(
            "🚀 Launch 3D Engine",
            width="stretch",
            key="btn_launch",
            disabled=(latest_nerf_cfg is None),
        ):
            if latest_nerf_cfg is not None:
                start_nerf_viewer(latest_nerf_cfg)
    with col2:
        if st.button("⛔ Kill Viewer", width="stretch", key="btn_kill"):
            _kill_viewer()
            st.success("Viewer stopped.")

    proc = st.session_state.get("viewer_proc")
    if proc is not None:
        if proc.poll() is None:
            st.success("Neural Engine is running! If blank, wait a few seconds for weight loading.")
            components.iframe("http://localhost:7007", height=800, scrolling=False)
        else:
            st.warning("Viewer process exited unexpectedly. Click Launch to restart.")
            del st.session_state["viewer_proc"]
