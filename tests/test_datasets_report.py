import json

import cv2
import numpy as np

from omniguard import datasets as ds
from omniguard.config import DetectorConfig
from omniguard.report import render
from omniguard.train import DEFAULT_CLASSES


def test_label_map_covers_own_classes():
    lm = DetectorConfig().label_map
    assert all(lm[c] == c for c in DEFAULT_CLASSES)


def _row(name, cx, cy, w, h):
    return [DEFAULT_CLASSES.index(name), cx, cy, w, h]


def test_gt_events():
    rows = [_row("person", 0.3, 0.5, 0.1, 0.4), _row("no_helmet", 0.3, 0.32, 0.05, 0.05),
            _row("forklift", 0.42, 0.5, 0.1, 0.3)]
    assert ds.gt_events(rows, 1000, 1000) == ["no_helmet", "person_near_forklift"]
    far = [_row("person", 0.1, 0.5, 0.05, 0.2), _row("forklift", 0.9, 0.5, 0.1, 0.3)]
    assert ds.gt_events(far, 1000, 1000) == []


def test_build_clips(tmp_path):
    root = tmp_path / "set"
    (root / "images" / "test").mkdir(parents=True)
    (root / "labels" / "test").mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(str(root / "images" / "test" / f"{i}.jpg"), np.full((90, 160, 3), 120, np.uint8))
        rows = [_row("no_vest", 0.5, 0.5, 0.2, 0.3)] if i == 1 else []
        (root / "labels" / "test" / f"{i}.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))
    labels = json.loads(open(ds.build_clips({"clean": root}, tmp_path / "clips", per_clip=2, fps=5,
                                            size=(160, 90))).read())
    assert len(labels["clips"]) == 2
    ev = labels["clips"][0]["events"]
    assert ev == [{"kind": "no_vest", "start_s": 4.0, "end_s": 6.0, "image": "1.jpg"}]
    cap = cv2.VideoCapture(str(tmp_path / "clips" / labels["clips"][0]["path"]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 2 * 4 * 5


def test_report_renders_measured_values(tmp_path):
    meta = {"gpu": "TestGPU", "baseline_weights": "b.pt", "finetuned_weights": "f.pt", "rare_classes": ["forklift"],
            "omniverse_used": False}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    pc = {"forklift": 0.5}
    (tmp_path / "compare_clean.json").write_text(json.dumps({
        "b.pt": {"mAP50": 0.5, "mean_recall": 0.5, "per_class_recall": pc, "rare_class_recall": 0.5},
        "f.pt": {"mAP50": 0.6, "mean_recall": 0.6, "per_class_recall": {"forklift": 0.56}, "rare_class_recall": 0.56}}))
    md = render(tmp_path)
    assert "TestGPU" in md and "50.0%" in md and "56.0%" in md and "+6.0 pts, +12.0% relative" in md
    assert "**not** used" in md
    assert "| low_light | not run" in md
