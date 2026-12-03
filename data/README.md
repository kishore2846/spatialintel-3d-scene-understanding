# Data Directory

Raw videos, extracted frames, COLMAP databases, Nerfstudio workspaces, and intermediate `.npz`/`.ply` scene artifacts are excluded from version control via [`.gitignore`](../.gitignore).

## Expected Scene Layout

Place a monocular input video at `data/raw_videos/scene_001.mp4` (or `data/scenes/scene_001/video.mp4` as configured in [`configs/config.yaml`](../configs/config.yaml)). Running the pipeline generates the following layout:

```text
data/
├── raw_videos/
│   └── scene_001.mp4
└── scenes/
    └── scene_001/
        ├── frames_raw/              # Output of extract_frames.py
        ├── frames_subsampled/       # Output of subsample.py (blur + SSIM filtered)
        ├── images_preprocessed/     # Output of preprocess.py (resized / CLAHE)
        ├── colmap/                  # Output of run_colmap.py
        │   ├── database.db
        │   ├── sparse/0/            # cameras.bin, images.bin, points3D.bin
        │   └── undistorted/         # Undistorted images + COLMAP text model
        ├── nerfstudio/              # Output of run_nerf.py (transforms.json + images)
        ├── semantic_2d/             # Output of semantic_mapping.py & sam_segmentation.py
        │   ├── scene_graph_2d.json
        │   ├── scene_graph_sam.json
        │   ├── masks/               # Compressed per-instance .npz binary masks
        │   ├── weights/             # Downloaded SAM checkpoint (.pth)
        │   └── visualizations/
        └── semantic_3d/             # Output of ray_projection.py
            └── scene_graph_3d.json
```

## Capture Guidelines

For reliable COLMAP Structure-from-Motion and Nerfstudio reconstruction:

- Capture a static scene with consistent illumination.
- Move the camera smoothly with sufficient visual overlap (~60–80% between consecutive retained frames) and 360° or multi-angle parallax around objects of interest.
- Avoid rapid rotational motion that causes motion blur.
- Avoid purely rotational camera sweeps without translation (minimal parallax degrades triangulation and depth estimation).
