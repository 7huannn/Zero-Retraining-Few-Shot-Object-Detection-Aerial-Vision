"""YOLOE detector driven by a visual prompt built from synthetic drone views."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

from .config import PipelineConfig
from .support import Cutout, paste


class YOLOEDetector:
    """Proposal generator for one target."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.model: YOLOE | None = None

    def set_target(self, cutouts: list[Cutout], backgrounds: list[np.ndarray]) -> None:
        """Build the prompt embedding and load it in a fresh model.

        Fresh models on purpose: ultralytics fuses a model on its first prediction, and
        `YOLOE.set_classes` silently ignores new embeddings when the class name is unchanged.
        Reusing one instance therefore keeps the prompt of the previous video.
        """
        cfg, rng = self.config, random.Random(self.config.seed)
        prompter = YOLOE(cfg.yoloe_weights).to(cfg.device)
        embeddings = []
        for background in backgrounds:
            image = background.copy()
            boxes = [paste(image, c, rng.uniform(*cfg.prompt_size_px), rng) for c in cutouts]
            embeddings.append(F.normalize(self._embed(prompter, image, boxes), dim=-1))
        del prompter

        self.model = YOLOE(cfg.yoloe_weights).to(cfg.device)
        self.model.model.set_classes(["target"], torch.cat(embeddings).mean(0, keepdim=True))

    def _embed(self, model: YOLOE, image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> torch.Tensor:
        predictor = YOLOEVPSegPredictor(
            overrides={
                "task": "segment", "mode": "predict", "save": False, "verbose": False,
                "batch": 1, "device": self.config.device, "imgsz": self.config.imgsz,
            },
            _callbacks=model.callbacks,
        )
        model.model.model[-1].nc = 1
        model.model.names = ["target"]
        predictor.set_prompts({"bboxes": np.array(boxes, np.float32), "cls": np.zeros(len(boxes), np.int32)})
        predictor.setup_model(model=model.model)
        return predictor.get_vpe(image)

    def detect(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Return one [N, 5] array (x1, y1, x2, y2, conf) per frame, best first."""
        cfg = self.config
        results = self.model.predict(
            frames, imgsz=cfg.imgsz, conf=cfg.det_conf, iou=0.6, max_det=cfg.top_k,
            half=cfg.device != "cpu", device=cfg.device, verbose=False, save=False,
        )
        return [r.boxes.data[:, :5].float().cpu().numpy() for r in results]
