"""Helper utilities for Segment Anything Model (SAM) checkpoint retrieval and mask overlays."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np

SAM_MODELS = {
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
    "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
}


def check_sam_weights(model_type: str, weights_dir: str) -> str:
    """Download official Meta SAM weights if not already cached locally."""
    weights_path = Path(weights_dir)
    weights_path.mkdir(parents=True, exist_ok=True)

    url = SAM_MODELS.get(model_type)
    if not url:
        raise ValueError(f"Unknown SAM model type: {model_type}")

    filename = url.split("/")[-1]
    filepath = weights_path / filename

    if not filepath.exists():
        print(f"Downloading SAM {model_type} weights ({filename})...")
        try:
            urllib.request.urlretrieve(url, str(filepath))
        except Exception as exc:
            if filepath.exists():
                filepath.unlink()
            raise RuntimeError(
                f"Failed to download SAM weights from {url}: {exc}"
            ) from exc
        print("Download complete.")

    return str(filepath)


def load_scene_graph(filepath: str) -> Any:
    """Load a JSON scene graph into memory."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def overlay_masks(
    image_bgr: np.ndarray,
    masks_with_labels: List[Tuple[np.ndarray, str]],
    alpha: float = 0.5,
) -> np.ndarray:
    """Alpha-blend a list of boolean masks onto a BGR image with deterministic colors."""
    img_overlay = image_bgr.copy()
    if not masks_with_labels:
        return img_overlay

    np.random.seed(42)
    colors = np.random.randint(
        0, 255, size=(len(masks_with_labels), 3), dtype=np.uint8
    )

    for i, (mask, _label) in enumerate(masks_with_labels):
        mask_bool = mask.astype(bool)
        if not mask_bool.any():
            continue

        color = colors[i]
        roi = img_overlay[mask_bool]
        color_layer = np.broadcast_to(color, roi.shape).copy()
        blended = cv2.addWeighted(roi, 1.0 - alpha, color_layer, alpha, 0)
        img_overlay[mask_bool] = blended

    return img_overlay
