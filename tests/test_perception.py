"""Unit tests for src/perception/ (YOLOv8 semantic mapping and SAM segmentation)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception.sam_segmentation import run_instance_segmentation
from perception.sam_utils import overlay_masks
from perception.semantic_mapping import run_semantic_mapping


class _FakeBox:
    def __init__(self, xyxy, cls_id, conf):
        self.xyxy = [torch.tensor(xyxy, dtype=torch.float32)]
        self.cls = torch.tensor([cls_id], dtype=torch.int64)
        self.conf = torch.tensor([conf], dtype=torch.float32)


class _FakeYOLOResult:
    def __init__(self, img, boxes):
        self._img = img
        self.boxes = boxes

    def plot(self):
        return self._img.copy()


def test_run_semantic_mapping_mocked_yolo(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "semantic_2d"
    img_dir.mkdir()

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    cv2.imwrite(str(img_dir / "frame_00000.jpg"), frame)

    fake_model = MagicMock()
    fake_model.names = {0: "person", 56: "chair"}
    fake_model.return_value = [
        _FakeYOLOResult(frame, [_FakeBox([10.0, 20.0, 60.0, 80.0], 56, 0.91)])
    ]

    with patch("perception.semantic_mapping.YOLO", return_value=fake_model):
        run_semantic_mapping(str(img_dir), str(out_dir), batch_size=2, yolo_model="yolov8n.pt")

    out_json = out_dir / "scene_graph_2d.json"
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    dets = data["frames"]["frame_00000.jpg"]
    assert len(dets) == 1
    assert dets[0]["class_name"] == "chair"
    assert (out_dir / "visualizations" / "frame_00000.jpg").exists()


def test_run_instance_segmentation_mocked_sam(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "semantic_2d"
    img_dir.mkdir()
    out_dir.mkdir()

    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "frame_00000.jpg"), frame)

    sg2d = {
        "frames": {
            "frame_00000.jpg": [
                {
                    "class_id": 56,
                    "class_name": "chair",
                    "confidence": 0.9,
                    "bbox": [8.0, 8.0, 48.0, 48.0],
                }
            ]
        }
    }
    sg2d_path = out_dir / "scene_graph_2d.json"
    sg2d_path.write_text(json.dumps(sg2d), encoding="utf-8")

    fake_sam = MagicMock()
    fake_sam.to.return_value = fake_sam

    fake_predictor = MagicMock()
    fake_predictor.transform.apply_boxes_torch.side_effect = lambda b, _shape: b
    mask_tensor = torch.ones((1, 1, 64, 64), dtype=torch.bool)
    score_tensor = torch.tensor([[0.94]], dtype=torch.float32)
    fake_predictor.predict_torch.return_value = (mask_tensor, score_tensor, None)

    with (
        patch("perception.sam_segmentation.check_sam_weights", return_value="fake.pth"),
        patch.dict("perception.sam_segmentation.sam_model_registry", {"vit_b": lambda checkpoint: fake_sam}),
        patch("perception.sam_segmentation.SamPredictor", return_value=fake_predictor),
    ):
        run_instance_segmentation(str(img_dir), str(sg2d_path), str(out_dir), model_type="vit_b")

    sam_json = out_dir / "scene_graph_sam.json"
    assert sam_json.exists()
    enriched = json.loads(sam_json.read_text(encoding="utf-8"))
    entry = enriched["frames"]["frame_00000.jpg"][0]
    assert entry["mask_confidence"] > 0.9
    assert (out_dir / entry["mask_path"]).exists()


def test_overlay_masks_handles_empty_mask() -> None:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    empty_mask = np.zeros((32, 32), dtype=bool)
    out = overlay_masks(img, [(empty_mask, "chair")])
    assert out.shape == img.shape
    assert np.array_equal(out, img)
