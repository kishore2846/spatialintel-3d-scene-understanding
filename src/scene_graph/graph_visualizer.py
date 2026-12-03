"""Phase 8 — Topological Proximity Graph Visualization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.spatial.distance import pdist, squareform


def generate_topology_graph(
    scene_graph_path: str,
    output_path: str,
    distance_threshold: float = 7.0,
) -> None:
    """
    Render a 2D Network Topology graph linking 3D semantic objects
    based on their pairwise Euclidean proximity.
    """
    sg_path = Path(scene_graph_path)
    if not sg_path.exists():
        raise FileNotFoundError(f"Scene graph not found: {sg_path}")

    with open(sg_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    objects = data.get("objects", [])
    if not objects:
        print("Empty scene graph. Nothing to visualize.")
        return

    names = [obj["name"] for obj in objects]
    positions = np.array([obj["position"] for obj in objects], dtype=np.float64)
    observations = [obj["observations"] for obj in objects]

    dist_matrix = squareform(pdist(positions))
    graph = nx.Graph()

    for i, name in enumerate(names):
        size = 800 + (np.log1p(observations[i]) * 400)
        graph.add_node(i, label=name, size=size)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dist = dist_matrix[i, j]
            if dist < distance_threshold:
                weight = max(0.5, 3.0 - (dist / (distance_threshold / 3.0)))
                graph.add_edge(i, j, weight=weight, distance=dist)

    plt.figure(figsize=(12, 10), facecolor="white")
    pos = nx.kamada_kawai_layout(graph)
    node_sizes = [graph.nodes[n]["size"] for n in graph.nodes]

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_size=node_sizes,
        node_color="#3498db",
        alpha=0.8,
        edgecolors="#2980b9",
        linewidths=2.5,
    )

    edges = graph.edges()
    weights = [graph[u][v]["weight"] * 2.5 for u, v in edges]
    nx.draw_networkx_edges(
        graph,
        pos,
        edgelist=edges,
        width=weights,
        edge_color="#bdc3c7",
        alpha=0.7,
    )

    labels = nx.get_node_attributes(graph, "label")
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        font_size=11,
        font_family="sans-serif",
        font_weight="bold",
        font_color="#2c3e50",
    )

    edge_labels = {
        (u, v): f"{graph[u][v]['distance']:.1f}m"
        for u, v in edges
        if graph[u][v]["distance"] < (distance_threshold * 0.4)
    }
    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=9,
        font_color="#e74c3c",
        label_pos=0.45,
        bbox=dict(boxstyle="round4,pad=0.3", fc="white", alpha=0.9, ec="white"),
    )

    plt.title(
        "Phase 8: 3D Topological Scene Inference Network",
        fontsize=18,
        fontweight="bold",
        color="#2c3e50",
        pad=20,
    )
    plt.axis("off")
    plt.tight_layout()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    print(f"[OK] Publication-quality topological graph saved to: {out_file}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate 2D Topological Relational Graph from 3D Scene Map"
    )
    parser.add_argument("--scene_graph", required=True, help="Path to scene_graph_3d.json")
    parser.add_argument(
        "--output",
        required=True,
        help="Output path for the PNG image (e.g. outputs/topology_graph.png)",
    )
    args = parser.parse_args()
    generate_topology_graph(args.scene_graph, args.output)
