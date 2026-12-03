"""Pinhole camera ray unprojection and Nerfstudio transforms parsing."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import numpy.typing as npt


def parse_transform_frames(
    transforms: Dict[str, Any],
) -> Dict[str, npt.NDArray[np.float64]]:
    """
    Map frame filenames to 4x4 camera-to-world (c2w) matrices from transforms.json.
    """
    frame_map: Dict[str, npt.NDArray[np.float64]] = {}
    for frame in transforms.get("frames", []):
        file_path = frame.get("file_path")
        matrix = frame.get("transform_matrix")
        if file_path is None or matrix is None:
            continue
        frame_map[Path(file_path).name] = np.asarray(matrix, dtype=np.float64)
    return frame_map


def rays_from_pixels(
    u: npt.ArrayLike,
    v: npt.ArrayLike,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
    c2w: npt.NDArray[np.float64],
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Unproject 2D pixel coordinates (u, v) into world-space ray origins and unit directions.

    Args:
        u: Horizontal pixel coordinate(s).
        v: Vertical pixel coordinate(s).
        fl_x: Focal length along x in pixels.
        fl_y: Focal length along y in pixels.
        cx: Principal point x in pixels.
        cy: Principal point y in pixels.
        c2w: 4x4 camera-to-world homogeneous transform matrix.

    Returns:
        Tuple of (origins, world_dirs), each of shape (N, 3) when u, v are 1D arrays.
    """
    u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
    v_arr = np.atleast_1d(np.asarray(v, dtype=np.float64))

    dir_x = (u_arr - cx) / float(fl_x)
    dir_y = (v_arr - cy) / float(fl_y)
    dir_z = np.ones_like(dir_x, dtype=np.float64)

    dirs_cam = np.stack([dir_x, dir_y, dir_z], axis=-1)
    norms = np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_cam = dirs_cam / np.maximum(norms, 1e-12)

    rot = c2w[:3, :3]
    world_dirs = dirs_cam @ rot.T
    origins = np.broadcast_to(c2w[:3, 3], world_dirs.shape).copy()
    return origins, world_dirs
