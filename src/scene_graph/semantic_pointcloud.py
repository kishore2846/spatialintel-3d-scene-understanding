"""Phase 7 — Semantic 3D Point Cloud Generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def generate_semantic_pcd(scene_graph_path: str, output_path: str) -> None:
    """
    Generate an Open3D semantic point cloud from 3D ray-projected object centroids.
    Expands each centroid into a uniformly sampled colored sphere scaled by observations.
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        print("Error: Open3D is required. Please install via: pip install open3d")
        raise SystemExit(1) from exc

    sg_path = Path(scene_graph_path)
    out_path = Path(output_path)

    if not sg_path.exists():
        print(f"Error: Missing 3D Scene Graph at {sg_path}")
        raise SystemExit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(sg_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    objects = data.get("objects", [])
    if not objects:
        print("Empty scene graph.")
        return

    print(f"\nPhase 7: Generating Semantic 3D Point Cloud for {len(objects)} detected objects...")

    all_points = []
    all_colors = []
    max_radius = 0.2

    np.random.seed(42)
    class_colors = {}

    for obj in objects:
        name = obj["name"]
        centroid = np.array(obj["position"], dtype=np.float64)
        obs_count = obj["observations"]

        if name not in class_colors:
            class_colors[name] = np.random.rand(3)

        color = class_colors[name]
        num_points_in_sphere = min(5000, 500 + (obs_count * 100))
        radius = min(1.0, 0.2 + (np.log1p(obs_count) * 0.1))
        max_radius = max(max_radius, radius)

        phi = np.random.uniform(0, 2 * np.pi, num_points_in_sphere)
        costheta = np.random.uniform(-1, 1, num_points_in_sphere)
        u = np.random.uniform(0, 1, num_points_in_sphere)

        theta = np.arccos(costheta)
        r = radius * np.cbrt(u)

        x = centroid[0] + r * np.sin(theta) * np.cos(phi)
        y = centroid[1] + r * np.sin(theta) * np.sin(phi)
        z = centroid[2] + r * np.cos(theta)

        sphere_points = np.vstack((x, y, z)).T
        sphere_colors = np.tile(color, (num_points_in_sphere, 1))

        all_points.append(sphere_points)
        all_colors.append(sphere_colors)

    final_points = np.vstack(all_points)
    final_colors = np.vstack(all_colors)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(final_points)
    pcd.colors = o3d.utility.Vector3dVector(final_colors)

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=max_radius * 2.0, max_nn=30
        )
    )
    o3d.io.write_point_cloud(str(out_path), pcd)

    print("\n[OK] Semantic Point Cloud Successfully Generated!")
    print(f"Total semantic vertices: {len(final_points)}")
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate an interactive Semantic Point Cloud from a 3D Scene Graph."
    )
    parser.add_argument("--scene_graph", required=True, help="Path to scene_graph_3d.json")
    parser.add_argument("--output", required=True, help="Path to save the output PLY file")
    args = parser.parse_args()
    generate_semantic_pcd(args.scene_graph, args.output)
