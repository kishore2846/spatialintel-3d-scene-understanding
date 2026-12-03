# SPATIALINTEL: Post-Hoc Multi-View Semantic Lifting from Monocular Video for LLM-Queryable 3D Scene Understanding

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Maintainer](https://img.shields.io/badge/Maintainer-kishore2846-181717.svg)](https://github.com/kishore2846)

---

## 1. Introduction

**SPATIALINTEL** is an end-to-end computer vision and 3D scene understanding pipeline that transforms a single monocular RGB video into:
1. A calibrated camera trajectory and sparse Structure-from-Motion (SfM) reconstruction via **COLMAP**,
2. A dense neural volumetric representation (**Nerfacto** or **Splatfacto / 3D Gaussian Splatting**) via **Nerfstudio**,
3. Multi-view 2D object detections (**YOLOv8**) and box-prompted instance masks (**Segment Anything Model — SAM**),
4. A post-hoc **3D semantic centroid scene graph** (`scene_graph_3d.json`) lifted via pinhole ray projection, and
5. A natural-language **LLM spatial reasoning interface** (Google Gemini, OpenAI GPT-4o, or HuggingFace Mistral-7B) unified inside an interactive **Streamlit** dashboard.

Unlike joint semantic-NeRF training methods (e.g., Semantic-NeRF, LERF) that distill semantic features inside the volumetric optimization loop, SPATIALINTEL decouples 3D reconstruction from 2D foundation-model perception through **post-hoc multi-view semantic lifting**.

---

## 2. Project Overview

| Attribute | Details |
|---|---|
| **Research Topic** | Post-Hoc Multi-View Semantic Lifting from Monocular Video for LLM-Queryable 3D Scene Understanding |
| **Domain** | Artificial Intelligence / Computer Vision / 3D Scene Understanding |
| **Core Stack** | Python, PyTorch, OpenCV, COLMAP, Nerfstudio (`nerfacto` / `splatfacto`), Ultralytics YOLOv8, Meta SAM, Open3D, NetworkX, Plotly, Streamlit |
| **LLM Providers** | Google Gemini (`google-generativeai`), OpenAI GPT-4o (`openai`), HuggingFace Inference API (`Mistral-7B-Instruct-v0.2`) |
| **Repository Maintainer** | [Lalithkishore (`kishore2846`)](https://github.com/kishore2846) |

---

## 3. Problem Statement

Consumer RGB smartphones capture monocular video streams with rich visual appearance, yet lack metric depth sensors (LiDAR/RGB-D) or structured object-level semantics. Reconstructing a photorealistic 3D scene alone does not allow downstream intelligent agents or users to query *"Where is the laptop relative to the bed?"* or inspect topological object relationships. Conversely, running 2D object detectors per frame produces fragmented 2D bounding boxes without shared 3D world coordinates. Bridging raw monocular video, multi-view geometry, pretrained 2D vision foundation models, and LLM reasoning—without retraining detectors or modifying NeRF optimization—remains a practical engineering and research challenge.

---

## 4. Motivation

- **Sensor accessibility:** Standard monocular smartphone video eliminates the need for specialized RGB-D rigs or calibrated multi-camera setups.
- **Modular post-hoc lifting:** Decoupling 2D perception (`YOLOv8 + SAM`) from 3D reconstruction (`COLMAP + Nerfstudio`) allows swapping pretrained perception backbones without retraining the neural radiance field.
- **Human-accessible 3D querying:** Serializing lifted 3D object centroids into a compact JSON scene graph enables off-the-shelf LLMs to answer spatial queries and drive lightweight WebGL / topological visualizations.

---

## 5. Complete System Architecture

![SPATIALINTEL Pipeline Overview](assets/architecture/figure_pipeline.png)

```mermaid
flowchart TD
    A["Monocular Video Input"] --> B["Frame Extraction"]
    B --> C["COLMAP Structure from Motion"]
    C --> D["Camera Pose Estimation"]
    D --> E["NeRF Reconstruction using Nerfstudio"]
    B --> F["YOLOv8 Object Detection"]
    F --> G["SAM Segmentation"]
    E --> H["3D Semantic Mapping"]
    G --> H
    H --> I["3D Scene Graph Construction"]
    I --> J["LLM-Based Spatial Reasoning"]
    J --> K["Natural Language Scene Understanding"]

    classDef input fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef vision fill:#dcfce7,stroke:#16a34a,color:#111827
    classDef spatial fill:#fef3c7,stroke:#d97706,color:#111827
    classDef reasoning fill:#f3e8ff,stroke:#9333ea,color:#111827

    class A,B input
    class C,D,E,F,G vision
    class H,I spatial
    class J,K reasoning
```

Detailed diagrams for every subsystem—data processing, CV perception, 3D reconstruction, semantic lifting, and LLM spatial reasoning—are documented in [`docs/architecture/architecture.md`](docs/architecture/architecture.md).

### Multi-View Ray Projection Concept

![Multi-View Ray Projection](assets/architecture/ray_projection_figure.png)

---

## 6. End-to-End Processing Pipeline

1. **Monocular Video → Frame Extraction (`extract_frames.py`)**: Decodes input video with OpenCV (`cv2.VideoCapture`) at a fixed frame interval (default `5`), writing `frame_00000.jpg`, `frame_00001.jpg`, ...
2. **Quality Filtering & Preprocessing (`subsample.py`, `preprocess.py`)**:
   - Rejects motion-blurred frames whose grayscale Laplacian variance `Var(∇²I)` falls below `blur_threshold` (`100.0`).
   - Rejects near-duplicate consecutive views with `SSIM > ssim_threshold` (`0.95`).
   - Optionally resizes (`INTER_AREA`) and equalizes luminance in LAB color space (CLAHE).
3. **COLMAP Structure-from-Motion (`run_colmap.py`)**: Extracts SIFT features (`PINHOLE`, `single_camera=1`), performs exhaustive (or sequential in `colmap_pipeline.py`) RANSAC feature matching, runs incremental bundle adjustment (`mapper`), and undistorts frames (`image_undistorter`).
4. **Camera Pose Conversion & NeRF Reconstruction (`run_nerf.py`)**: Runs `ns-process-data images --skip-colmap` to export Nerfstudio `transforms.json` (camera intrinsics + 4×4 `c2w` matrices) and trains `nerfacto` (2048 rays/batch) or `splatfacto` (`--high_res`).
5. **YOLOv8 Object Detection (`semantic_mapping.py`)**: Runs batched inference with pretrained `yolov8n.pt` (COCO classes) and outputs `scene_graph_2d.json`.
6. **SAM Instance Segmentation (`sam_segmentation.py`)**: Prompts Meta's pretrained SAM (`vit_b`/`vit_l`/`vit_h`) with each YOLOv8 bounding box (`multimask_output=False`), storing compressed `.npz` binary masks and `scene_graph_sam.json`.
7. **3D Semantic Lifting (`ray_projection.py`)**: Computes 2D bounding-box centers, unprojects normalized rays through pinhole intrinsics, rotates rays to world space via `c2w[:3, :3]`, projects along an experimental simulated depth (`2.0 + N(0, 0.5)`), and averages per-class 3D points into `scene_graph_3d.json`.
8. **Scene Graph & Geometric Export (`semantic_pointcloud.py`, `graph_visualizer.py`, `src/evaluation/`)**: Builds Open3D spherical point clouds (`semantic_pcd.ply`), 2D Kamada-Kawai proximity graphs (`topology_graph.png`), TSDF meshes (`tsdf_mesh.ply`), and 360° interpolated videos.
9. **LLM-Based Spatial Reasoning (`spatial_agent.py`, `app.py`)**: Formats `scene_graph_3d.json` into coordinate summaries and queries Gemini, GPT-4o, or Mistral-7B via CLI or the Streamlit dashboard.

---

## 7. Technologies and Libraries

- **Photogrammetry & Neural Rendering:** COLMAP (`v3.8+`), Nerfstudio (`nerfacto`, `splatfacto`), PyTorch (`>=2.1`), FFmpeg
- **Computer Vision & Perception:** OpenCV, scikit-image (SSIM), Ultralytics YOLOv8, Meta Segment Anything (`segment_anything`)
- **3D Geometry & Graph Visualization:** NumPy, SciPy (`pdist`/`squareform`), Open3D, NetworkX, Matplotlib, Plotly
- **LLM & UI:** Google `google-generativeai`, OpenAI (`gpt-4o`), Requests (HuggingFace Inference API), Streamlit, PyYAML, tqdm, pytest

---

## 8. Repository Structure

```text
spatialintel-3d-scene-understanding/
├── README.md
├── LICENSE                              # Apache License 2.0
├── NOTICE                               # License and third-party attribution notices
├── .gitignore
├── requirements.txt
├── environment.yml
├── app.py                               # 4-tab Streamlit dashboard
│
├── configs/
│   └── config.yaml                      # Centralized pipeline hyperparameters
│
├── src/
│   ├── __init__.py
│   ├── utils/                           # Shared pipeline utilities
│   │   ├── camera_utils.py              # Pinhole unprojection & transforms.json parser
│   │   ├── config_loader.py             # YAML config loader
│   │   ├── io_helpers.py                # Deterministic image globbing & JSON I/O
│   │   ├── logger.py                    # Structured logging & phase_timer
│   │   ├── subprocess_runner.py         # Safe CLI runner & Windows/PyTorch 2.6 patches
│   │   └── validators.py                # Schema validators & RNG seeding
│   ├── preprocessing/
│   │   ├── extract_frames.py            # Fixed-interval video frame extraction
│   │   ├── subsample.py                 # Laplacian blur + SSIM deduplication
│   │   ├── preprocess.py                # Parallel resize & LAB CLAHE equalization
│   │   └── video_to_frames.py           # Prototype extractor with metadata.json
│   ├── reconstruction/
│   │   ├── run_colmap.py                # Automated COLMAP SfM pipeline
│   │   └── colmap_pipeline.py           # Prototype COLMAP wrapper (sequential/exhaustive)
│   ├── nerf/
│   │   └── run_nerf.py                  # Nerfstudio data prep + nerfacto/splatfacto training
│   ├── perception/
│   │   ├── semantic_mapping.py          # Batched YOLOv8 2D detection -> scene_graph_2d.json
│   │   ├── sam_segmentation.py          # Box-prompted SAM masks -> scene_graph_sam.json
│   │   └── sam_utils.py                 # SAM weight download & mask overlay helpers
│   ├── semantic_mapping/
│   │   └── ray_projection.py            # Multi-view ray projection -> scene_graph_3d.json
│   ├── scene_graph/
│   │   ├── scene_graph_core.py          # Single-image 2D SceneGraph relations prototype
│   │   ├── semantic_pointcloud.py       # Open3D semantic sphere cloud (.ply)
│   │   └── graph_visualizer.py          # NetworkX Kamada-Kawai 2D topology graph
│   ├── spatial_reasoning/
│   │   └── spatial_agent.py             # SpatialAgent + Gemini/OpenAI/HuggingFace dispatch
│   └── evaluation/
│       ├── evaluate_nerf.py             # ns-eval (PSNR, SSIM, LPIPS)
│       ├── export_mesh.py               # ns-export (TSDF / Poisson .ply mesh)
│       └── render_video.py              # ns-render (interpolate / spiral .mp4)
│
├── scripts/
│   └── dump_ns_render_help.py           # Helper to dump Nerfstudio render CLI options
│
├── tests/
│   ├── test_utils.py
│   ├── test_preprocessing.py
│   ├── test_perception.py
│   ├── test_reconstruction_and_nerf.py
│   ├── test_semantic_lifting.py
│   ├── test_scene_graph.py
│   ├── test_spatial_agent.py
│   └── test_dashboard.py
│
├── evaluation/
│   ├── README.md
│   ├── metrics/
│   │   └── scene_001_nerfacto_metrics.json
│   └── results/
│       ├── scene_001_scene_graph_3d.json
│       └── scene_001_topology_graph.png
│
├── docs/
│   ├── project_overview.md
│   ├── roadmap.md
│   ├── architecture/
│   │   └── architecture.md              # 6 subsystem Mermaid architecture diagrams
│   └── methodology/
│       ├── technical_doc_part1.md
│       └── technical_doc_part2.md
│
├── assets/
│   ├── architecture/                    # Pipeline & ray-projection PDF/TeX/PNG diagrams
│   └── figures/                         # IEEE result figure script & PDF
│
└── data/
    └── README.md                        # Input data guidelines & scene layout
```

---

## 9. Installation Instructions

### Prerequisites
- Python 3.10+ (3.11 tested for core/unit modules)
- CUDA-capable GPU (recommended for `nerfacto` / `splatfacto`, YOLOv8 FP16, and SAM)
- System binaries on `PATH`:
  - **COLMAP** (`colmap`) — [COLMAP Installation](https://colmap.github.io/install.html)
  - **FFmpeg** (`ffmpeg`) — required for `ns-render` `.mp4` video export

### Install via `pip`
```bash
git clone https://github.com/kishore2846/spatialintel-3d-scene-understanding.git
cd spatialintel-3d-scene-understanding
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Install via Conda (`environment.yml`)
```bash
conda env create -f environment.yml
conda activate spatialintel
```

---

## 10. Environment Setup

- **LLM API Keys (Optional):** Set environment variables instead of hardcoding secrets:
  ```bash
  # Windows PowerShell
  $env:GEMINI_API_KEY="your_google_ai_studio_key"
  $env:OPENAI_API_KEY="your_openai_key"
  ```
  HuggingFace Inference API (`Mistral-7B-Instruct-v0.2`) requires no API key, though rate limits may apply.
- **Pretrained Weights:**
  - `yolov8n.pt` is automatically downloaded by Ultralytics on first run.
  - SAM checkpoints (`sam_vit_b_01ec64.pth`, etc.) are automatically downloaded by [`src/perception/sam_utils.py`](src/perception/sam_utils.py).

---

## 11. Input Data Requirements

Place an input monocular video at `data/raw_videos/scene_001.mp4` (or configure `pipeline.input_video` in [`configs/config.yaml`](configs/config.yaml)). See [`data/README.md`](data/README.md) for capture guidelines (static scene, smooth motion, 60–80% frame overlap, multi-angle parallax).

---

## 12. How to Execute Each Pipeline Module

All commands assume execution from the repository root:

```bash
# 1. Phase 1 — Frame extraction, blur/SSIM filtering, preprocessing
python src/preprocessing/extract_frames.py --video data/raw_videos/scene_001.mp4 --output data/scenes/scene_001/frames_raw --interval 5
python src/preprocessing/subsample.py --input data/scenes/scene_001/frames_raw --output data/scenes/scene_001/frames_subsampled --blur_threshold 100.0 --ssim_threshold 0.95
python src/preprocessing/preprocess.py --input data/scenes/scene_001/frames_subsampled --output data/scenes/scene_001/images_preprocessed

# 2. Phase 2 — COLMAP Structure-from-Motion
python src/reconstruction/run_colmap.py --images data/scenes/scene_001/images_preprocessed --workspace data/scenes/scene_001/colmap

# 3. Phase 3 — Nerfstudio data conversion & NeRF / 3DGS training
python src/nerf/run_nerf.py --colmap_undistorted data/scenes/scene_001/colmap/undistorted --images data/scenes/scene_001/images_preprocessed --ns_workspace data/scenes/scene_001/nerfstudio --train

# 4. Phase 4 — 2D Detection (YOLOv8), Instance Segmentation (SAM), and 3D Lifting
python src/perception/semantic_mapping.py --images data/scenes/scene_001/images_preprocessed --output data/scenes/scene_001/semantic_2d --model yolov8n.pt --confidence 0.25
python src/perception/sam_segmentation.py --images data/scenes/scene_001/images_preprocessed --scene_graph data/scenes/scene_001/semantic_2d/scene_graph_2d.json --output data/scenes/scene_001/semantic_2d --model vit_b
python src/semantic_mapping/ray_projection.py --scene_graph_sam data/scenes/scene_001/semantic_2d/scene_graph_sam.json --transforms data/scenes/scene_001/nerfstudio/transforms.json --output data/scenes/scene_001/semantic_3d

# 5. Phase 5 — LLM Spatial Reasoning (CLI)
python src/spatial_reasoning/spatial_agent.py --scene_graph_3d data/scenes/scene_001/semantic_3d/scene_graph_3d.json --provider gemini --query "Where is the bed relative to the laptop?"

# 6. Evaluation, Video Render, and Mesh Export
python src/evaluation/evaluate_nerf.py --config outputs/nerfstudio/nerfacto/<timestamp>/config.yml --output outputs/metrics
python src/evaluation/render_video.py --config outputs/nerfstudio/nerfacto/<timestamp>/config.yml --output outputs/scene_001_final_render_interpolate.mp4 --trajectory interpolate
python src/evaluation/export_mesh.py --config outputs/nerfstudio/nerfacto/<timestamp>/config.yml --output_dir outputs/mesh --method tsdf

# 7. Scene Graph Point Cloud & Topology Visualizations
python src/scene_graph/semantic_pointcloud.py --scene_graph data/scenes/scene_001/semantic_3d/scene_graph_3d.json --output outputs/semantic_pcd.ply
python src/scene_graph/graph_visualizer.py --scene_graph data/scenes/scene_001/semantic_3d/scene_graph_3d.json --output outputs/topology_graph.png

# 8. Launch Interactive Streamlit Dashboard
streamlit run app.py

# 9. Run Automated Verification Tests
python -m pytest tests -v
```

### Example Python Usage (`SpatialAgent`)

```python
from src.spatial_reasoning.spatial_agent import SpatialAgent

agent = SpatialAgent(
    scene_graph_path="evaluation/results/scene_001_scene_graph_3d.json",
    provider="gemini",  # or "openai" / "huggingface"
    api_key="YOUR_API_KEY",
)
print(agent.query("Where is the bed located relative to the laptop?"))
```

---

## 13. Expected Outputs

- `data/scenes/<scene>/images_preprocessed/*.jpg` — curated sharp multi-view images
- `data/scenes/<scene>/colmap/sparse/0/*.bin` & `undistorted/` — COLMAP sparse point cloud and camera poses
- `data/scenes/<scene>/nerfstudio/transforms.json` & `outputs/nerfstudio/<model>/<timestamp>/config.yml` — Nerfstudio camera calibration and trained checkpoints
- `data/scenes/<scene>/semantic_2d/scene_graph_2d.json`, `scene_graph_sam.json`, `masks/*.npz` — 2D detections and compressed SAM masks
- `data/scenes/<scene>/semantic_3d/scene_graph_3d.json` — aggregated 3D class centroids (`name`, `position`, `observations`)
- `outputs/metrics/evaluation_metrics.json`, `outputs/mesh/tsdf_mesh.ply`, `outputs/semantic_pcd.ply`, `outputs/topology_graph.png`

---

## 14. Experimental Evaluation

All evaluation artifacts and status labels are documented in [`evaluation/README.md`](evaluation/README.md).
- **Recorded Scene Evaluation (`scene_001`):** Includes the `ns-eval` metrics JSON (`nerfacto` trained to step `29,999`) and the resulting 9-class `scene_graph_3d.json` (`bed`, `bottle`, `mouse`, `laptop`, `cup`, `refrigerator`, `airplane`, `cell phone`, `skis`).
- **Locally Verified Modules:** Unit and integration tests across preprocessing, ray projection, scene-graph relations, topology plotting, and LLM agent formatting (`pytest`), plus generating `evaluation/results/scene_001_topology_graph.png` from [`evaluation/results/scene_001_scene_graph_3d.json`](evaluation/results/scene_001_scene_graph_3d.json).
- **Excluded Heavy Artifacts:** Raw video (`scene_001.mp4`), COLMAP `database.db`, and Nerfstudio checkpoints are excluded via `.gitignore`; full training and `ns-eval` require local scene data.

---

## 15. Quantitative Performance Metrics

### NeRF Novel-View Synthesis (`scene_001` — `nerfacto`, step 29,999)

Source: [`evaluation/metrics/scene_001_nerfacto_metrics.json`](evaluation/metrics/scene_001_nerfacto_metrics.json) (recorded `ns-eval` output):

| Metric | Mean | Std. Dev. | Notes |
|---|---|---|---|
| **PSNR** | `23.8922 dB` | `± 1.7093` | Higher is better |
| **SSIM** | `0.7960` | `± 0.0399` | Closer to `1.0` is better |
| **LPIPS** | `0.1427` | `± 0.0525` | Lower is better |
| **Ray Throughput** | `45,391.16 rays/s` | `± 2,027.44` | Evaluation render speed |
| **Render FPS** | `0.0974 FPS` | `± 0.0044` | Full-frame evaluation rate |

### Unverified / Not Yet Evaluated Metrics

- **Object Detection (YOLOv8) & SAM Mask Quality:** Not yet evaluated against ground-truth labels (zero-shot pretrained COCO inference).
- **3D Localization Accuracy:** Not yet evaluated against ground-truth 3D coordinates (note that [`assets/figures/fig3_results.py`](assets/figures/fig3_results.py) uses synthetic Gaussian perturbations when ground truth is absent).

---

## 16. Visual Results

### 2D Topological Proximity Graph (`scene_001`)

Generated by running [`src/scene_graph/graph_visualizer.py`](src/scene_graph/graph_visualizer.py) on [`evaluation/results/scene_001_scene_graph_3d.json`](evaluation/results/scene_001_scene_graph_3d.json):

![Scene 001 Topological Graph](evaluation/results/scene_001_topology_graph.png)



---

## 17. Limitations

1. **Simulated Depth in Ray Projection:** [`src/semantic_mapping/ray_projection.py`](src/semantic_mapping/ray_projection.py) samples heuristic depths (`2.0 + rng.normal(0.0, 0.5)`) rather than marching rays through the trained NeRF density field, introducing metric depth bias for objects far from `2.0` units.
2. **Class-Level Centroid Collapse:** All detections sharing a COCO label (e.g., two chairs) are averaged into a single class centroid without instance clustering or multi-object tracking.
3. **SAM Masks Not Consumed Downstream:** `sam_segmentation.py` generates compressed `.npz` masks, but `ray_projection.py` currently casts rays through 2D bounding-box centers instead of mask pixel centroids.
4. **Closed-Set COCO Vocabulary & Occasional False Positives:** Zero-shot `yolov8n.pt` can emit spurious indoor detections (e.g., `airplane` / `skis` in `scene_001_scene_graph_3d.json`).
5. **Arbitrary COLMAP World Frame & Stateless LLM Turns:** Without gravity alignment, axis directions depend on the initial COLMAP frame pair; Tab 3 queries send single-turn scene context without multi-turn conversation memory.

---

## 18. Future Improvements

- Replace heuristic ray depth with expected ray termination depth queried from the trained Nerfstudio `nerfacto` / `splatfacto` model.
- Use SAM binary mask centroids (or erode-and-sample pixel rays) combined with 3D DBSCAN / Hungarian tracking to separate multiple instances of the same class and estimate 3D oriented bounding boxes.
- Add COLMAP Manhattan/gravity alignment so directional terms (`left`, `above`, `in front`) align consistently with room axes.
- Benchmark 3D localization accuracy (RMSE / 3D IoU) on a ground-truth indoor dataset such as ScanNet or Replica.

---

## 19. License

This project is distributed under the [Apache License, Version 2.0](LICENSE). See [`NOTICE`](NOTICE) for copyright and third-party attribution notices.
