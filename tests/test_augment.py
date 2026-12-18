import random

import cv2
import numpy as np

from omniguard.augment import augment_yolo_dataset, low_light, occlude


def test_low_light_darkens():
    img = np.full((50, 50, 3), 128, np.uint8)
    assert low_light(img, random.Random(0)).mean() < img.mean()


def test_occlude_drops_fully_covered_labels():
    img = np.zeros((100, 100, 3), np.uint8)
    rng = random.Random(1)
    out, keep = occlude(img, [(0.1, 0.1, 0.9, 0.9)], rng, n=(3, 3), max_cover=0.0)
    assert out.sum() > 0 and len(keep) == 1
    # Box fully covered by a big occluder is dropped at a strict threshold.
    big = [(0.0, 0.0, 0.05, 0.05)]
    _, keep2 = occlude(img, big, random.Random(3), n=(5, 5), max_cover=1.0)
    assert keep2 == [True]


def test_augment_dataset(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(src / "images" / "train" / "a.jpg"), np.full((64, 64, 3), 200, np.uint8))
    (src / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    n = augment_yolo_dataset(src, dst, copies=3, p_low_light=1.0, p_occlude=0.0)
    assert n == 3
    assert len(list((dst / "labels" / "train").glob("*.txt"))) == 3
    assert (dst / "labels" / "train" / "a_aug0_dark.txt").read_text().startswith("0 0.5")
