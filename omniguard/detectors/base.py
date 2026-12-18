from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from ..types import Detection


class Detector(ABC):
    """Batched object detector. Returns one detection list per input image."""

    labels: set[str] = set()

    @abstractmethod
    def detect(self, images: list[np.ndarray]) -> list[list[Detection]]: ...

    def warmup(self) -> None:  # pragma: no cover - optional
        pass


class StaticDetector(Detector):
    """Test/demo detector driven by a callback: fn(image_index_in_batch, image) -> detections."""

    def __init__(self, fn: Callable[[np.ndarray], list[Detection]], labels: set[str]) -> None:
        self.fn = fn
        self.labels = labels

    def detect(self, images: list[np.ndarray]) -> list[list[Detection]]:
        return [self.fn(img) for img in images]
