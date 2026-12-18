"""Ultralytics YOLO detector (PyTorch or TensorRT engine), batched across streams."""

from __future__ import annotations

import logging

import numpy as np

from ..config import DetectorConfig
from ..types import Detection
from .base import Detector

log = logging.getLogger(__name__)


class YoloDetector(Detector):
    def __init__(self, cfg: DetectorConfig) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Install GPU extras: pip install -e '.[gpu]'") from e
        self.cfg = cfg
        self.model = YOLO(cfg.weights, task="detect")
        names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
        self._cls_to_label = {i: cfg.label_map.get(n, cfg.label_map.get(n.lower())) for i, n in names.items()}
        unmapped = [names[i] for i, v in self._cls_to_label.items() if v is None]
        if unmapped:
            log.warning("Model classes with no label_map entry (ignored): %s", unmapped)
        self.labels = {v for v in self._cls_to_label.values() if v}
        self._is_engine = str(cfg.weights).endswith(".engine")
        log.info("Loaded %s on %s, labels=%s", cfg.weights, cfg.device, sorted(self.labels))

    def warmup(self) -> None:
        dummy = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8)
        for _ in range(3):
            self.detect([dummy])

    def detect(self, images: list[np.ndarray]) -> list[list[Detection]]:
        if not images:
            return []
        results = self.model.predict(
            images, imgsz=self.cfg.imgsz, conf=self.cfg.conf, iou=self.cfg.iou,
            device=self.cfg.device, half=self.cfg.half and not self._is_engine, verbose=False,
        )
        out: list[list[Detection]] = []
        for r in results:
            dets = []
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                for b, c, k in zip(xyxy, conf, cls):
                    label = self._cls_to_label.get(int(k))
                    if label:
                        dets.append(Detection(label, float(c), tuple(float(v) for v in b)))
            out.append(dets)
        return out


def export_tensorrt(weights: str, imgsz: int = 640, batch: int = 4, half: bool = True) -> str:
    """Export a .pt model to a TensorRT engine (run on the target GPU)."""
    from ultralytics import YOLO

    path = YOLO(weights).export(format="engine", imgsz=imgsz, batch=batch, half=half, dynamic=batch > 1)
    return str(path)
