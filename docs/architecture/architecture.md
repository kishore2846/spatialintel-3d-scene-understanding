# SPATIALINTEL System Architecture

This document provides six Mermaid diagrams mapped directly to the implemented modules under [`src/`](../../src/) and [`app.py`](../../app.py).

---

## 1. Overall System Architecture

```mermaid
flowchart TD
    VID["Monocular Video (.mp4)"] --> PRE["src/preprocessing (extract, subsample, preprocess)"]
    PRE --> REC["src/reconstruction/run_colmap.py (COLMAP SfM)"]
    PRE --> PER["src/perception (YOLOv8 + Meta SAM)"]

    REC --> NERF["src/nerf/run_nerf.py (Nerfstudio)"]
    NERF -->|"transforms.json"| LIFT["src/semantic_mapping/ray_projection.py"]
    NERF -->|"config.yml + checkpoint"| EVAL["src/evaluation (eval, mesh, render)"]

    PER -->|"scene_graph_sam.json"| LIFT
    LIFT -->|"scene_graph_3d.json"| SG["src/scene_graph (PCD + Topology)"]
    LIFT -->|"scene_graph_3d.json"| LLM["src/spatial_reasoning/spatial_agent.py"]

    SG --> UI["app.py (Streamlit 4-Tab Dashboard)"]
    EVAL --> UI
    LLM --> UI
    NERF -->|"ns-viewer port 7007"| UI
    CFG["configs/config.yaml + src/utils"] -.-> UI
```

---

## 2. Data Processing Pipeline

```mermaid
flowchart LR
    IN["Input Video (.mp4)"] --> EX["extract_frames.py (Fixed Interval)"]
    EX --> SUB1["subsample.py (Laplacian Blur Filter >= 100.0)"]
    SUB1 --> SUB2["subsample.py (SSIM Deduplication <= 0.95)"]
    SUB2 --> PP["preprocess.py (INTER_AREA Resize + LAB CLAHE)"]
    PP --> OUT["images_preprocessed/"]
    IN -.->|"Standalone Prototype"| V2F["video_to_frames.py (Crop + metadata.json)"]
```

---

## 3. Computer Vision and Object Detection Pipeline

```mermaid
flowchart LR
    IMG["images_preprocessed/"] --> YOLO["semantic_mapping.py (Pretrained YOLOv8n)"]
    YOLO -->|"validate_scene_graph_2d"| SG2D["scene_graph_2d.json"]
    YOLO --> VIS1["visualizations/ (YOLO BBoxes)"]

    SG2D --> SAM["sam_segmentation.py (Meta SAM predict_torch)"]
    IMG --> SAM
    W["sam_utils.py (Official SAM Checkpoints)"] -.-> SAM

    SAM -->|"multimask_output=False"| MASKS["masks/*.npz (Compressed Binary Masks)"]
    SAM --> SGSAM["scene_graph_sam.json"]
    SAM --> VIS2["visualizations/ (Alpha Mask Overlays)"]
```

---

## 4. 3D Reconstruction Pipeline

```mermaid
flowchart LR
    IMGS["Preprocessed Frames"] --> FE["COLMAP feature_extractor (SIFT, PINHOLE)"]
    FE --> FM["COLMAP exhaustive_matcher"]
    FM --> MAP["COLMAP mapper (Bundle Adjustment)"]
    MAP --> UND["COLMAP image_undistorter"]

    UND --> NSP["run_nerf.py (ns-process-data --skip-colmap)"]
    NSP --> TRAIN{"--high_res?"}
    TRAIN -->|"False (Default)"| NERO["ns-train nerfacto (2048 rays/batch)"]
    TRAIN -->|"True"| SPLAT["ns-train splatfacto (3DGS)"]

    NERO --> CKPT["config.yml + step-*.ckpt"]
    SPLAT --> CKPT
    CKPT --> EV["evaluate_nerf.py (ns-eval: PSNR, SSIM, LPIPS)"]
    CKPT --> MESH["export_mesh.py (ns-export tsdf / poisson)"]
    CKPT --> VID["render_video.py (ns-render interpolate / spiral)"]
```

---

## 5. Semantic Lifting and Scene Graph Pipeline

```mermaid
flowchart LR
    SGSAM["scene_graph_sam.json"] --> BBOX["Compute 2D BBox Centers (cx, cy)"]
    TF["transforms.json (Intrinsics + 4x4 c2w)"] --> UNPROJ["camera_utils.rays_from_pixels"]
    BBOX --> UNPROJ

    UNPROJ --> DEPTH["Simulated Depth Heuristic (Normal(2.0, 0.5))"]
    DEPTH --> LIFT["World 3D Ray Point (origin + dir * depth)"]
    LIFT --> AGG["Per-Class Mean Centroid + validate_scene_graph_3d"]
    AGG --> SG3D["scene_graph_3d.json"]

    SG3D --> PCD["semantic_pointcloud.py (Open3D Spherical PCD)"]
    SG3D --> TOPO["graph_visualizer.py (NetworkX Kamada-Kawai)"]
```

---

## 6. LLM-Based Spatial Reasoning Pipeline

```mermaid
flowchart LR
    SG3D["scene_graph_3d.json"] --> LOAD["spatial_agent.py (load_scene_graph_3d)"]
    LOAD --> FMT["format_scene_context(top_k)"]
    FMT --> AGENT["SpatialAgent.query(user_query)"]

    AGENT -->|"Gemini"| GEM["query_gemini (Flash model)"]
    AGENT -->|"OpenAI"| OAI["query_openai (GPT-4o)"]
    AGENT -->|"HuggingFace"| HF["query_huggingface (Mistral-7B-Instruct-v0.2)"]

    GEM --> OUT["Natural Language Spatial Response"]
    OAI --> OUT
    HF --> OUT
```
