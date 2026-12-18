from .base import Detector, StaticDetector
from .yolo import YoloDetector

__all__ = ["Detector", "StaticDetector", "YoloDetector", "build_detector"]


def build_detector(cfg) -> Detector:
    return YoloDetector(cfg)
