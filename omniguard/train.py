"""Fine-tune YOLOv8 on real + Omniverse-synthetic + augmented data, and compare checkpoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

DEFAULT_CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest", "forklift", "pallet", "box", "spill", "debris"]


def build_data_yaml(roots: list[str], out: str, classes: list[str] = DEFAULT_CLASSES,
                    val_roots: list[str] | None = None) -> str:
    """Write an Ultralytics data.yaml that trains on several YOLO-layout dataset roots.

    Each root must contain images/train (and optionally images/val). Validation
    defaults to the *real* data only (first root) so synthetic data cannot
    inflate the scores.
    """
    train = [str(Path(r).resolve() / "images" / "train") for r in roots]
    vals = val_roots or roots[:1]
    val = [str(Path(r).resolve() / "images" / "val") for r in vals]
    data = {"train": train, "val": val, "names": dict(enumerate(classes))}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(data, sort_keys=False))
    return out


def finetune(data_yaml: str, base: str = "yolov8s.pt", epochs: int = 80, imgsz: int = 640, batch: int = 32,
             device: str = "0", project: str = "runs/omniguard", name: str = "finetune", **overrides) -> str:
    from ultralytics import YOLO

    model = YOLO(base)
    # Newer Ultralytics nests relative project dirs under runs/<task>/; an absolute path avoids that.
    project = str(Path(project).resolve())
    model.train(
        data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, device=device, project=project, name=name,
        # Photometric aug complements the synthetic low-light data; mosaic/erasing help with occlusion.
        hsv_v=0.5, hsv_s=0.6, erasing=0.4, mosaic=1.0, close_mosaic=10, patience=20, cos_lr=True,
        **({"exist_ok": True, "seed": 0, "deterministic": True} | overrides),
    )
    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    best = Path(save_dir or Path(project) / name) / "weights" / "best.pt"
    log.info("best checkpoint: %s", best)
    return str(best)


def compare_checkpoints(weights: list[str], data_yaml: str, imgsz: int = 640, device: str = "0",
                        rare_classes: list[str] | None = None, out: str | None = None) -> dict:
    """Image-level per-class recall for each checkpoint on the same val split."""
    from ultralytics import YOLO

    report = {}
    for w in weights:
        m = YOLO(w).val(data=data_yaml, imgsz=imgsz, device=device, verbose=False)
        names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
        # box.r holds per-class recall for the classes present in the val set (ap_class_index).
        per_class = {names[int(c)]: float(r) for c, r in zip(m.box.ap_class_index, m.box.r)}
        rare = [per_class[c] for c in (rare_classes or []) if c in per_class]
        report[w] = {
            "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
            "mean_recall": float(m.box.mr), "per_class_recall": per_class,
            "rare_class_recall": sum(rare) / len(rare) if rare else None,
        }
    if len(weights) >= 2:
        a, b = report[weights[0]], report[weights[-1]]
        report["delta_last_vs_first"] = {
            "mean_recall": b["mean_recall"] - a["mean_recall"],
            "rare_class_recall": (b["rare_class_recall"] - a["rare_class_recall"]
                                  if a["rare_class_recall"] is not None and b["rare_class_recall"] is not None
                                  else None),
        }
    if out:
        Path(out).write_text(json.dumps(report, indent=2))
    return report
