"""Public-data experiment kit (used by the RunPod one-command run).

Uses the Ultralytics *Construction-PPE* dataset (CC BY 4.0, ~1,000 images):
https://docs.ultralytics.com/datasets/detect/construction-ppe/

Steps:
  1. download + remap its classes onto OmniGuard's (`train.DEFAULT_CLASSES`)
  2. split its 200 val images into val (model selection) and a held-out test set
  3. make low-light and occlusion variants of the test set (labels kept consistent)
  4. turn test images into short videos with ground-truth events, for event-level
     recall through the full pipeline, and for the 4-stream RTSP benchmark
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from .augment import low_light, occlude
from .geometry import box_gap
from .train import DEFAULT_CLASSES

log = logging.getLogger(__name__)

CPPE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
# Construction-PPE class names -> OmniGuard class names. Gloves/boots/goggles are dropped.
CPPE_MAP = {"helmet": "helmet", "vest": "vest", "Person": "person", "no_helmet": "no_helmet",
            "no_vest": "no_vest", "forklift": "forklift"}
# The three least frequent OmniGuard classes in Construction-PPE train labels
# (forklift 275, no_vest 437, no_helmet 634 instances): the "rare hazard" classes.
RARE_CLASSES = ["forklift", "no_vest", "no_helmet"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def download_cppe(dest: str | Path) -> Path:
    dest = Path(dest)
    root = dest / "construction-ppe"
    if (root / "data.yaml").exists():
        return root
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "construction-ppe.zip"
    if not zpath.exists():
        log.info("downloading %s", CPPE_URL)
        urllib.request.urlretrieve(CPPE_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    return root


def _read_labels(p: Path) -> list[list[float]]:
    if not p.exists():
        return []
    return [[float(x) for x in line.split()] for line in p.read_text().splitlines() if len(line.split()) == 5]


def _write_labels(p: Path, rows: list[list[float]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in rows))


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy(src, dst)


def remap_cppe(src_root: str | Path, dst_root: str | Path, test_frac: float = 0.5, seed: int = 0) -> dict:
    """Write train / val / test in OmniGuard class order. Returns split sizes."""
    src_root, dst_root = Path(src_root), Path(dst_root)
    names = yaml.safe_load((src_root / "data.yaml").read_text())["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    idx = {c: i for i, c in enumerate(DEFAULT_CLASSES)}
    cmap = {int(k): idx[CPPE_MAP[v]] for k, v in names.items() if v in CPPE_MAP}
    rng = random.Random(seed)
    sizes = {"train": 0, "val": 0, "test": 0}
    for split in ("train", "val"):
        imgs = sorted(p for p in (src_root / "images" / split).iterdir() if p.suffix.lower() in IMG_EXT)
        if split == "val":
            rng.shuffle(imgs)
        n_test = int(len(imgs) * test_frac) if split == "val" else 0
        for i, img in enumerate(imgs):
            out_split = "test" if i < n_test else split
            rows = [[cmap[int(r[0])], *r[1:]] for r in _read_labels(src_root / "labels" / split / f"{img.stem}.txt")
                    if int(r[0]) in cmap]
            _link(img, dst_root / "images" / out_split / img.name)
            _write_labels(dst_root / "labels" / out_split / f"{img.stem}.txt", rows)
            sizes[out_split] += 1
    return sizes


def class_counts(root: str | Path, split: str) -> dict[str, int]:
    counts = {c: 0 for c in DEFAULT_CLASSES}
    for p in (Path(root) / "labels" / split).glob("*.txt"):
        for r in _read_labels(p):
            counts[DEFAULT_CLASSES[int(r[0])]] += 1
    return counts


def make_variant(src_root: str | Path, dst_root: str | Path, mode: str, split: str = "test",
                 seed: int = 0) -> int:
    """Low-light or occlusion copy of one split, every image transformed (p=1)."""
    src_root, dst_root = Path(src_root), Path(dst_root)
    rng = random.Random(seed)
    n = 0
    for img_path in sorted((src_root / "images" / split).iterdir()):
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        rows = _read_labels(src_root / "labels" / split / f"{img_path.stem}.txt")
        if mode == "low_light":
            out, keep = low_light(img, rng), [True] * len(rows)
        elif mode == "occlusion":
            boxes = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for _, cx, cy, w, h in rows]
            out, keep = occlude(img, boxes, rng, n=(2, 4))
        else:
            raise ValueError(mode)
        o = dst_root / "images" / split / f"{img_path.stem}.jpg"
        o.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(o), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        _write_labels(dst_root / "labels" / split / f"{img_path.stem}.txt", [r for r, k in zip(rows, keep) if k])
        n += 1
    return n


def write_split_yaml(root: str | Path, out: str | Path, train: str = "train", val: str = "val") -> str:
    root = Path(root).resolve()
    data = {"path": str(root), "train": f"images/{train}", "val": f"images/{val}",
            "names": dict(enumerate(DEFAULT_CLASSES))}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(data, sort_keys=False))
    return str(out)


# ----------------------------------------------------------------- clips
def _letterbox(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    W, H = size
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(w * s), int(h * s)
    canvas = np.zeros((H, W, 3), np.uint8)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, x0, y0


def gt_events(rows: list[list[float]], w: int, h: int, forklift_proximity: float = 0.6) -> list[str]:
    """Which OmniGuard event kinds an image's ground truth implies."""
    names = [DEFAULT_CLASSES[int(r[0])] for r in rows]
    kinds = []
    if "no_helmet" in names:
        kinds.append("no_helmet")
    if "no_vest" in names:
        kinds.append("no_vest")

    def px(r):
        _, cx, cy, bw, bh = r
        return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)

    persons = [px(r) for r, n in zip(rows, names) if n == "person"]
    forks = [px(r) for r, n in zip(rows, names) if n == "forklift"]
    if any(box_gap(p, f) <= forklift_proximity * (p[3] - p[1]) for p in persons for f in forks):
        kinds.append("person_near_forklift")
    return kinds


def build_clips(variants: dict[str, str | Path], out_dir: str | Path, split: str = "test",
                per_clip: int = 10, hold_s: float = 2.0, gap_s: float = 2.0, fps: int = 10,
                size: tuple[int, int] = (1280, 720), limit: int | None = None) -> str:
    """Make eval clips: each image is held `hold_s`, then `gap_s` of black frames.

    The black gap is longer than the eval incident timeout and tracker memory, so
    neighbouring images never merge into one incident. Returns the labels.json path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for tag, root in variants.items():
        root = Path(root)
        imgs = sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in IMG_EXT)
        if limit:
            imgs = imgs[:limit]
        for c in range(0, len(imgs), per_clip):
            chunk = imgs[c:c + per_clip]
            name = f"{tag}_{c // per_clip:03d}.mp4"
            writer = cv2.VideoWriter(str(out_dir / name), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            events, t = [], 0.0
            black = np.zeros((size[1], size[0], 3), np.uint8)
            for img_path in chunk:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                frame, *_ = _letterbox(img, size)
                rows = _read_labels(root / "labels" / split / f"{img_path.stem}.txt")
                for k in gt_events(rows, img.shape[1], img.shape[0]):
                    events.append({"kind": k, "start_s": round(t, 2), "end_s": round(t + hold_s, 2),
                                   "image": img_path.name})
                for _ in range(int(hold_s * fps)):
                    writer.write(frame)
                for _ in range(int(gap_s * fps)):
                    writer.write(black)
                t += hold_s + gap_s
            writer.release()
            clips.append({"path": name, "stream_id": name[:-4], "tags": [tag], "events": events})
    labels = out_dir / "labels.json"
    labels.write_text(json.dumps({"clips": clips}, indent=1))
    return str(labels)


def build_bench_video(clip_paths: list[str | Path], out: str | Path, fps: int = 30,
                      size: tuple[int, int] = (1280, 720), seconds: float = 60.0) -> str:
    """Concatenate eval clips (no black gaps) into a 30 FPS benchmark source video."""
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    target = int(seconds * fps)
    while n < target:
        for p in clip_paths:
            cap = cv2.VideoCapture(str(p))
            while n < target:
                ok, img = cap.read()
                if not ok:
                    break
                if img.mean() < 1:  # skip black gap frames
                    continue
                writer.write(cv2.resize(img, size))
                n += 1
            cap.release()
            if n >= target:
                break
        if n == 0:
            break
    writer.release()
    return str(out)
