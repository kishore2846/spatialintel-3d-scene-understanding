"""
SPATIALINTEL – Single-Image 2D Scene Graph Core Module
------------------------------------------------------

Builds a 2D SceneGraph (objects + pairwise relations: left_of, right_of,
above, below, near) from YOLOv8 detections on a single image.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

import cv2
from ultralytics import YOLO


@dataclass
class SceneObject:
    """
    Represents one detected object in the scene.

    bbox is in pixel coordinates: (x_min, y_min, x_max, y_max).
    """

    obj_id: str
    label: str
    bbox: Tuple[int, int, int, int]
    confidence: float

    def center(self) -> Tuple[float, float]:
        """Return (cx, cy) center of the bounding box."""
        x_min, y_min, x_max, y_max = self.bbox
        return (x_min + x_max) / 2.0, (y_min + y_max) / 2.0

    def width(self) -> int:
        x_min, _, x_max, _ = self.bbox
        return x_max - x_min

    def height(self) -> int:
        _, y_min, _, y_max = self.bbox
        return y_max - y_min


@dataclass
class SceneGraph:
    """
    Simple 2D scene graph.

    objects: list of SceneObject nodes
    relations: list of dicts with {"subj": obj_id, "rel": relation_type, "obj": obj_id}
    """

    objects: List[SceneObject] = field(default_factory=list)
    relations: List[Dict] = field(default_factory=list)

    def add_object(self, obj: SceneObject) -> None:
        self.objects.append(obj)

    def compute_spatial_relations(
        self,
        near_threshold: float = 150.0,
        vertical_tolerance: float = 30.0,
    ) -> None:
        """Compute pairwise 2D spatial relations (left_of, right_of, above, below, near)."""
        self.relations.clear()

        for i in range(len(self.objects)):
            for j in range(len(self.objects)):
                if i == j:
                    continue

                a = self.objects[i]
                b = self.objects[j]

                cx_a, cy_a = a.center()
                cx_b, cy_b = b.center()

                horiz_rel = "left_of" if cx_a < cx_b else "right_of"

                if cy_a < cy_b - vertical_tolerance:
                    vert_rel = "above"
                elif cy_a > cy_b + vertical_tolerance:
                    vert_rel = "below"
                else:
                    vert_rel = None

                dist = math.dist((cx_a, cy_a), (cx_b, cy_b))
                is_near = dist < near_threshold

                self.relations.append({"subj": a.obj_id, "rel": horiz_rel, "obj": b.obj_id})
                if vert_rel is not None:
                    self.relations.append({"subj": a.obj_id, "rel": vert_rel, "obj": b.obj_id})
                if is_near:
                    self.relations.append({"subj": a.obj_id, "rel": "near", "obj": b.obj_id})

    def to_dict(self) -> Dict:
        return {
            "objects": [asdict(o) for o in self.objects],
            "relations": self.relations,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def pretty_print(self) -> None:
        """Print objects and relations in a human-readable format."""
        print("\n===== SCENE OBJECTS =====")
        for obj in self.objects:
            print(
                f"- {obj.obj_id}: {obj.label} "
                f"| bbox={obj.bbox} | conf={obj.confidence:.2f}"
            )

        print("\n===== SPATIAL RELATIONS =====")
        for r in self.relations:
            print(f"{r['subj']}  --{r['rel']}-->  {r['obj']}")
        print("============================\n")


def run_yolo_detection(
    image_path: str,
    model_path: str = "yolov8n.pt",
    conf_threshold: float = 0.3,
) -> List[SceneObject]:
    """Run a pretrained YOLO model on an image and return a list of SceneObject."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    print(f"[INFO] Loading YOLO model: {model_path}")
    model = YOLO(model_path)

    print(f"[INFO] Running inference on: {image_path}")
    results = model(image_path)[0]

    scene_objects: List[SceneObject] = []
    for idx, box in enumerate(results.boxes):
        cls_id = int(box.cls.item())
        label = model.names[cls_id]
        conf = float(box.conf.item())
        if conf < conf_threshold:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        scene_objects.append(
            SceneObject(
                obj_id=f"obj_{idx+1}",
                label=label,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=conf,
            )
        )

    print(f"[INFO] Total objects detected (after filtering): {len(scene_objects)}")
    return scene_objects


def visualize_detections(
    image_path: str,
    objects: List[SceneObject],
    output_path: str = "outputs/detections_overlay.jpg",
) -> None:
    """Draw bounding boxes and labels on the image and save the result."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    for obj in objects:
        x1, y1, x2, y2 = obj.bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{obj.label} {obj.confidence:.2f}"
        cv2.putText(
            img, text, (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
        )

    cv2.imwrite(output_path, img)
    print(f"[INFO] Saved detection visualization to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 2D SceneGraph from a single image.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights path")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--graph_out", default="outputs/scene_graph.json", help="Output JSON path")
    parser.add_argument("--vis_out", default="outputs/detections_overlay.jpg", help="Overlay path")
    args = parser.parse_args()

    objects = run_yolo_detection(
        image_path=args.image,
        model_path=args.model,
        conf_threshold=args.conf,
    )

    scene_graph = SceneGraph()
    for obj in objects:
        scene_graph.add_object(obj)

    scene_graph.compute_spatial_relations(near_threshold=180.0, vertical_tolerance=30.0)
    scene_graph.pretty_print()
    scene_graph.save_json(args.graph_out)
    print(f"[INFO] Scene graph JSON saved to: {args.graph_out}")

    visualize_detections(image_path=args.image, objects=objects, output_path=args.vis_out)


if __name__ == "__main__":
    main()
