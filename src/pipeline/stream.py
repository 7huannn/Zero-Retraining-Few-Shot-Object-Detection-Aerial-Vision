"""Causal, real-time version of the pipeline: one frame in, one decision out."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import PipelineConfig
from .detector import YOLOEDetector
from .matcher import MobileCLIP2Matcher
from .motion import CameraMotion
from .support import SupportSegmenter
from .tracker import CausalSelector, Linker


class StreamTracker:
    """Detector every `detect_every` frames; boxes follow the camera motion in between.

    A box is only reported once its track has `min_hits` detections and is close to the
    strongest track seen so far, so an isolated false positive is never shown. Uses past frames only.
    """

    def __init__(self, config: PipelineConfig, support_dir: Path, first_frame: np.ndarray) -> None:
        self.config = config
        cutouts = SupportSegmenter(config.segmenter_weights).load_dir(support_dir)
        self.detector, self.matcher = YOLOEDetector(config), MobileCLIP2Matcher(config, batch=config.top_k)
        backgrounds = [first_frame] * config.num_backgrounds
        self.detector.set_target(cutouts, backgrounds)
        self.matcher.set_target(cutouts, backgrounds)
        height, width = first_frame.shape[:2]
        self.linker = Linker((width, height), config)
        self.select = CausalSelector(config)
        self.motion = CameraMotion()
        self.pool = ThreadPoolExecutor(1)
        self.frame = -1
        self._detect(first_frame)  # warm-up: the first GPU call compiles kernels

    def _detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        boxes = self.detector.detect([image])
        score, embedding = self.matcher.describe([image], boxes)[0]
        return np.column_stack([boxes[0], score]), embedding

    def update(self, image: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Return (box, score) for this frame, or None when the target is not visible."""
        self.frame += 1
        matrix: Future = self.pool.submit(self.motion.update, image)
        found = self._detect(image) if self.frame % self.config.detect_every == 0 else None
        self.linker.move(self.frame, matrix.result())
        self.linker.finished.clear()  # constant memory on endless streams
        if found is not None:
            self.linker.associate(self.frame, *found)

        return self.select(self.linker, self.frame)
