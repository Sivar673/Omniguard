"""Convert Replicator BasicWriter output (rgb + bounding_box_2d_tight) to YOLO format.

BasicWriter writes, per frame N:
  rgb_N.png
  bounding_box_2d_tight_N.npy          structured array: semanticId, x_min, y_min, x_max, y_max, occlusionRatio
  bounding_box_2d_tight_labels_N.json  {"<semanticId>": {"class": "<name>"}}

Boxes more occluded than --max-occlusion are dropped (nothing to learn from).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from omniguard.train import DEFAULT_CLASSES  # noqa: E402


def convert(src: Path, dst: Path, classes: list[str], val_frac: float = 0.1, max_occlusion: float = 0.85,
            seed: int = 0) -> int:
    rng = random.Random(seed)
    idx = {c: i for i, c in enumerate(classes)}
    n = 0
    for rgb in sorted(src.rglob("rgb_*.png")):
        fid = rgb.stem.split("_", 1)[1]
        npy = rgb.with_name(f"bounding_box_2d_tight_{fid}.npy")
        lab = rgb.with_name(f"bounding_box_2d_tight_labels_{fid}.json")
        if not npy.exists() or not lab.exists():
            continue
        img = cv2.imread(str(rgb))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = np.load(npy)
        labels = json.loads(lab.read_text())
        rows = []
        for b in boxes:
            name = labels.get(str(int(b["semanticId"])), {}).get("class")
            if name not in idx:
                continue
            occ = float(b["occlusionRatio"]) if "occlusionRatio" in b.dtype.names else 0.0
            if occ > max_occlusion:
                continue
            x1, y1, x2, y2 = (float(b[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
            if x2 <= x1 or y2 <= y1:
                continue
            rows.append(f"{idx[name]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                        f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        split = "val" if rng.random() < val_frac else "train"
        stem = f"ov_{rgb.parent.name}_{fid}"
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(rgb, dst / "images" / split / f"{stem}.png")
        (dst / "labels" / split / f"{stem}.txt").write_text("".join(rows))
        n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-occlusion", type=float, default=0.85)
    a = ap.parse_args()
    print(f"converted {convert(Path(a.src), Path(a.dst), DEFAULT_CLASSES, a.val_frac, a.max_occlusion)} frames")
