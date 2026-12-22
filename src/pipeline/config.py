"""Single configuration object of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PipelineConfig:
    """Linking and decision values were tuned on the 14 labelled videos of data/train."""

    # Weights
    yoloe_weights: str = "models/yoloe-11l-seg.pt"
    segmenter_weights: str = "models/birefnet-lite.onnx"
    clip_weights: str = "dfndr2b"  # open_clip tag or local checkpoint
    device: str = "auto"

    # Visual prompt
    num_backgrounds: int = 4
    prompt_size_px: tuple[float, float] = (20.0, 70.0)

    # Proposals
    imgsz: int = 1280
    det_conf: float = 1e-4
    top_k: int = 10
    detect_every: int = 5
    batch_size: int = 8

    # Linking (frames are video frames)
    match_weight: float = 30.0
    start_score: float = 4.0
    link_threshold: float = 0.2
    max_gap: int = 25
    smoothing: float = 0.7

    # Track decision
    min_hits: int = 3
    length_weight: float = 0.5
    self_weight: float = 5.0
    accept_score: float = 8.0
    accept_margin: float = 5.0
    extend: int = 8

    # Causal decision (stream.py only)
    clutter_weight: float = 0.0  # how much accept_score follows the background
    clutter_level: float = 14.0  # assumed until the background has been seen; high, so the start is strict

    seed: int = 42

    @classmethod
    def realtime(cls, **overrides) -> PipelineConfig:
        """Stricter values for stream.py, which cannot look at the rest of the video."""
        values = {
            "detect_every": 2, "match_weight": 20.0, "start_score": 0.0, "link_threshold": 0.4, "max_gap": 4,
            "min_hits": 2, "accept_score": 16.0, "accept_margin": 8.0, "clutter_weight": 0.75,
        }
        return cls(**(values | overrides))

    def __post_init__(self) -> None:
        if self.device == "auto":
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
