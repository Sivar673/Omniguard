"""Low-light and occlusion augmentation for YOLO-format datasets and clips.

Runs anywhere (CPU, no Omniverse). Use it to stretch real footage alongside the
Omniverse synthetic scenes before fine-tuning YOLOv8.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def low_light(img: np.ndarray, rng: random.Random, gamma: tuple[float, float] = (1.8, 3.2),
              noise: tuple[float, float] = (4.0, 12.0)) -> np.ndarray:
    """Darken with a gamma curve, cool the white balance, add sensor noise."""
    g = rng.uniform(*gamma)
    lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(img, lut)
    out = cv2.addWeighted(out, 1.0, np.full_like(out, (12, 4, 0)), 1.0, 0)  # slight blue cast (BGR)
    sigma = rng.uniform(*noise)
    n = np.random.default_rng(rng.randrange(1 << 30)).normal(0, sigma, out.shape)
    return np.clip(out.astype(np.int16) + n.astype(np.int16), 0, 255).astype(np.uint8)


def occlude(img: np.ndarray, boxes: list[tuple[float, float, float, float]], rng: random.Random,
            n: tuple[int, int] = (1, 3), max_cover: float = 0.6) -> tuple[np.ndarray, list[bool]]:
    """Paste rectangular occluders (racking-coloured bars / boxes) over random objects.

    Returns the image and a keep-mask: labels whose box is covered more than
    `max_cover` are dropped, since nothing recognisable is left to learn from.
    """
    h, w = img.shape[:2]
    out = img.copy()
    covered = np.zeros(len(boxes))
    for _ in range(rng.randint(*n)):
        if boxes and rng.random() < 0.8:
            bx = boxes[rng.randrange(len(boxes))]
            bw, bh = (bx[2] - bx[0]) * w, (bx[3] - bx[1]) * h
            ow, oh = bw * rng.uniform(0.3, 0.8), bh * rng.uniform(0.3, 0.8)
            ox = bx[0] * w + rng.uniform(0, max(1, bw - ow))
            oy = bx[1] * h + rng.uniform(0, max(1, bh - oh))
        else:
            ow, oh = w * rng.uniform(0.05, 0.2), h * rng.uniform(0.05, 0.3)
            ox, oy = rng.uniform(0, w - ow), rng.uniform(0, h - oh)
        color = rng.choice([(40, 90, 200), (60, 60, 60), (30, 120, 180), (150, 150, 150)])
        x1, y1, x2, y2 = int(ox), int(oy), int(ox + ow), int(oy + oh)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, -1)
        for i, b in enumerate(boxes):
            ix = max(0, min(x2, b[2] * w) - max(x1, b[0] * w))
            iy = max(0, min(y2, b[3] * h) - max(y1, b[1] * h))
            a = (b[2] - b[0]) * w * (b[3] - b[1]) * h
            if a > 0:
                covered[i] = min(1.0, covered[i] + ix * iy / a)
    return out, [c <= max_cover for c in covered]


def _read_yolo(lbl: Path) -> list[tuple[int, float, float, float, float]]:
    if not lbl.exists():
        return []
    rows = []
    for line in lbl.read_text().splitlines():
        p = line.split()
        if len(p) == 5:
            rows.append((int(p[0]), *map(float, p[1:])))
    return rows


def augment_yolo_dataset(src: str | Path, dst: str | Path, copies: int = 1, p_low_light: float = 0.6,
                         p_occlude: float = 0.6, seed: int = 0, splits: tuple[str, ...] | None = None) -> int:
    """src/dst follow the YOLO layout: images/<split>/*.jpg and labels/<split>/*.txt.

    `splits` limits which splits are augmented (e.g. ("train",) so val/test stay untouched).
    """
    src, dst = Path(src), Path(dst)
    rng = random.Random(seed)
    n = 0
    for img_path in sorted((src / "images").rglob("*")):
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        if splits is not None and img_path.relative_to(src / "images").parts[0] not in splits:
            continue
        rel = img_path.relative_to(src / "images")
        rows = _read_yolo((src / "labels" / rel).with_suffix(".txt"))
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for k in range(copies):
            out, keep = img, [True] * len(rows)
            tags = []
            if rng.random() < p_occlude:
                boxes = [(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2) for _, cx, cy, bw, bh in rows]
                out, keep = occlude(out, boxes, rng)
                tags.append("occ")
            if rng.random() < p_low_light:
                out = low_light(out, rng)
                tags.append("dark")
            if not tags:
                continue
            stem = f"{img_path.stem}_aug{k}_{'_'.join(tags)}"
            o_img = dst / "images" / rel.parent / f"{stem}.jpg"
            o_lbl = dst / "labels" / rel.parent / f"{stem}.txt"
            o_img.parent.mkdir(parents=True, exist_ok=True)
            o_lbl.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(o_img), out)
            o_lbl.write_text("".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
                                     for (c, cx, cy, bw, bh), kp in zip(rows, keep) if kp))
            n += 1
    return n


def augment_clip(src: str | Path, dst: str | Path, mode: str = "low_light", seed: int = 0) -> None:
    """Make a low-light or occluded variant of a video clip for evaluation."""
    rng = random.Random(seed)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    # Fixed per-clip params so the effect is temporally stable.
    g = rng.uniform(1.8, 3.0)
    occ = [(rng.uniform(0, 0.8), rng.uniform(0, 0.7), rng.uniform(0.08, 0.2), rng.uniform(0.15, 0.4))
           for _ in range(rng.randint(1, 3))]
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if mode in ("low_light", "both"):
            img = low_light(img, random.Random(rng.random()), gamma=(g, g))
        if mode in ("occlusion", "both"):
            for ox, oy, ow, oh in occ:
                cv2.rectangle(img, (int(ox * w), int(oy * h)), (int((ox + ow) * w), int((oy + oh) * h)),
                              (40, 90, 200), -1)
        out.write(img)
    cap.release()
    out.release()
