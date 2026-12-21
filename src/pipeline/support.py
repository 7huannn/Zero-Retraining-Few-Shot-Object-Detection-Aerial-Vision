"""Support-image handling: cut the target out of its photos and build synthetic drone views."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Cutout:
    """Target pixels of one support image, cropped to the object."""

    image: np.ndarray  # BGR, HxWx3
    mask: np.ndarray  # float32 in [0, 1], HxW


class SupportSegmenter:
    """Class-agnostic foreground segmentation (BiRefNet, ONNX)."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, weights: str) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        # The default arena keeps >12 GB of RAM for the life of the process.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def cutout(self, image: np.ndarray) -> Cutout | None:
        scale = 1024 / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        blob = cv2.resize(image, (1024, 1024))[:, :, ::-1].astype(np.float32) / 255.0
        blob = ((blob - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        logits = self.session.run(None, {self.input_name: blob})[0].squeeze()
        prob = cv2.resize(1.0 / (1.0 + np.exp(-logits)), (w, h))
        count, labels, stats, _ = cv2.connectedComponentsWithStats((prob > 0.5).astype(np.uint8))
        if count < 2:
            return None
        best = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        x, y, bw, bh, area = stats[best]
        if area < 0.005 * w * h:
            return None
        window = np.s_[y : y + bh, x : x + bw]
        return Cutout(image[window].copy(), (labels[window] == best).astype(np.float32))

    def load_dir(self, directory: Path) -> list[Cutout]:
        cutouts = []
        for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            image = cv2.imread(str(path))
            cutout = None if image is None else self.cutout(image)
            if cutout is None:
                print(f"[support] no object found in {path}, skipped")
            else:
                cutouts.append(cutout)
        if not cutouts:
            raise RuntimeError(f"No usable support image in {directory}")
        return cutouts


def paste(frame: np.ndarray, cutout: Cutout, size: float, rng: random.Random, turns: int = 0) -> tuple[int, int, int, int]:
    """Blend a cutout into `frame` in place (longest side = `size` px) and return its box."""
    image, mask = np.rot90(cutout.image, turns).copy(), np.rot90(cutout.mask, turns).copy()
    scale = size / max(image.shape[:2])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    h, w = image.shape[:2]
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)[..., None]
    x = rng.randint(0, frame.shape[1] - w - 1)
    y = rng.randint(0, frame.shape[0] - h - 1)
    region = frame[y : y + h, x : x + w]
    region[:] = (image * rng.uniform(0.55, 1.0) * mask + region * (1 - mask)).astype(np.uint8)
    return x, y, x + w, y + h
