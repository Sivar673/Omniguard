import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location(
    "r2y", Path(__file__).resolve().parents[1] / "tools" / "omniverse" / "replicator_to_yolo.py")
r2y = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2y)


def test_convert(tmp_path):
    src = tmp_path / "raw" / "RenderProduct_0"
    src.mkdir(parents=True)
    cv2.imwrite(str(src / "rgb_0000.png"), np.zeros((100, 200, 3), np.uint8))
    dt = np.dtype([("semanticId", "<u4"), ("x_min", "<i4"), ("y_min", "<i4"), ("x_max", "<i4"),
                   ("y_max", "<i4"), ("occlusionRatio", "<f4")])
    np.save(src / "bounding_box_2d_tight_0000.npy",
            np.array([(0, 20, 10, 60, 90, 0.1), (1, 0, 0, 10, 10, 0.95)], dtype=dt))
    (src / "bounding_box_2d_tight_labels_0000.json").write_text(
        json.dumps({"0": {"class": "person"}, "1": {"class": "box"}}))
    n = r2y.convert(tmp_path / "raw", tmp_path / "yolo", ["person", "box"], val_frac=0.0)
    assert n == 1
    txt = next((tmp_path / "yolo" / "labels" / "train").glob("*.txt")).read_text().split()
    assert txt[0] == "0" and abs(float(txt[1]) - 0.2) < 1e-6  # the 95%-occluded box was dropped
    assert len(txt) == 5
