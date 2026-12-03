"""Unit tests for src/preprocessing/ modules using synthetic OpenCV frames."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing.extract_frames import extract_frames
from preprocessing.preprocess import preprocess_images
from preprocessing.subsample import subsample_frames


def _make_synthetic_video(path: Path, num_frames: int = 10) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    assert writer.isOpened()
    for idx in range(num_frames):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + idx * 5, 20), (60 + idx * 5, 90), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_extract_frames_and_idempotency(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.avi"
    _make_synthetic_video(video_path, num_frames=10)

    out_dir = tmp_path / "frames_raw"
    extract_frames(str(video_path), str(out_dir), interval=5)
    saved = sorted(out_dir.glob("frame_*.jpg"))
    assert len(saved) == 2

    # Second call without force_recompute should skip cleanly
    extract_frames(str(video_path), str(out_dir), interval=1, force_recompute=False)
    assert len(list(out_dir.glob("frame_*.jpg"))) == 2

    with pytest.raises(ValueError):
        extract_frames(str(video_path), str(out_dir), interval=0)

    with pytest.raises(FileNotFoundError):
        extract_frames(str(tmp_path / "missing.mp4"), str(out_dir), interval=5)


def test_subsample_filters_blur_and_duplicates(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    # 1. Sharp checkerboard-like image
    sharp_a = np.zeros((128, 128, 3), dtype=np.uint8)
    sharp_a[::8, ::8] = 255
    cv2.line(sharp_a, (0, 0), (127, 127), (0, 255, 0), 2)

    # 2. Exact duplicate of sharp_a (should be removed by SSIM)
    sharp_dup = sharp_a.copy()

    # 3. Blurry flat image (Laplacian variance == 0 < 100)
    blurry = np.full((128, 128, 3), 128, dtype=np.uint8)

    # 4. Distinct sharp image
    sharp_b = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(sharp_b, (64, 64), 40, (255, 255, 255), 3)
    cv2.rectangle(sharp_b, (10, 10), (110, 110), (255, 0, 255), 2)

    cv2.imwrite(str(in_dir / "frame_00000.jpg"), sharp_a)
    cv2.imwrite(str(in_dir / "frame_00001.jpg"), sharp_dup)
    cv2.imwrite(str(in_dir / "frame_00002.jpg"), blurry)
    cv2.imwrite(str(in_dir / "frame_00003.jpg"), sharp_b)

    subsample_frames(str(in_dir), str(out_dir), blur_threshold=50.0, ssim_threshold=0.95, num_workers=2)
    kept = sorted(out_dir.glob("frame_*.jpg"))
    assert len(kept) == 2


def test_preprocess_resize_and_clahe(tmp_path: Path) -> None:
    in_dir = tmp_path / "raw"
    out_dir = tmp_path / "pp"
    in_dir.mkdir()

    img = np.random.randint(0, 255, (120, 240, 3), dtype=np.uint8)
    cv2.imwrite(str(in_dir / "frame_00000.jpg"), img)

    preprocess_images(
        str(in_dir),
        str(out_dir),
        target_width=120,
        target_height=-1,
        equalize=True,
        num_workers=1,
    )
    processed = cv2.imread(str(out_dir / "frame_00000.jpg"))
    assert processed is not None
    assert processed.shape[:2] == (60, 120)
