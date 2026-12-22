"""Leave-one-class-out estimate: tune on the other classes from scratch, score on the held-out one.

The parameters that shift each other are searched jointly, then every parameter on its own.
Uses cached features (CPU only, 5 to 20 minutes).
"""

import argparse
import itertools
import sys
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import load_boxes, score_video
from src.pipeline.config import PipelineConfig
from src.pipeline.extract import VideoFeatures
from src.pipeline.tracker import track_video, track_video_causal

# Search always starts here, not from the tuned defaults, so nothing leaks from the held-out class.
START = {
    "match_weight": 20, "start_score": 4, "link_threshold": 0.2, "max_gap": 25, "smoothing": 0.9, "min_hits": 3,
    "length_weight": 0.5, "self_weight": 5, "accept_score": 8, "accept_margin": 5, "extend": 2,
    "clutter_weight": 0,
}
JOINT = {  # a different match_weight or clutter_weight needs a different accept_score
    "match_weight": [20, 30, 40], "accept_score": [8, 10, 12, 14, 15, 16, 17, 18, 19, 21, 23],
}
GRID = JOINT | {
    "accept_margin": [3, 5, 8], "start_score": [0, 4, 8, 10], "link_threshold": [0.1, 0.2, 0.3, 0.4],
    "max_gap": [4, 5, 10, 25, 50], "min_hits": [2, 3, 4], "self_weight": [0, 3, 5, 10], "length_weight": [0, 0.5, 1],
}
CAUSAL_ONLY = {"clutter_weight": [0, 0.5, 0.75, 1]}
OFFLINE_ONLY = {"smoothing": [0.5, 0.7, 0.9], "extend": [2, 4, 8, 12]}


def load(annotations: str, features: Path, causal: bool) -> None:
    global TRUTH, FEATURES, TRACK, EVERY
    TRUTH, TRACK = load_boxes(annotations, "annotations"), track_video_causal if causal else track_video
    FEATURES = {name: VideoFeatures.load(features / f"{name}.npz") for name in TRUTH}
    EVERY = int(np.diff(next(iter(FEATURES.values())).detected_frames[:2])[0])


def score(job: tuple) -> float:
    values, name = job
    result = TRACK(FEATURES[name], replace(PipelineConfig(device="cpu", detect_every=EVERY), **dict(values)))
    boxes = {f: tuple(np.rint(b)) for f, (b, _) in result.items()}
    return score_video(boxes, TRUTH[name], len(FEATURES[name].motion))["st_iou"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/train/annotations/annotations.json")
    parser.add_argument("--features", type=Path, default=Path("preprocessed_data/train"))
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    names = sorted(load_boxes(args.annotations, "annotations"))
    classes = np.array([n.rsplit("_", 1)[0] for n in names])
    grid = GRID | (CAUSAL_ONLY if args.causal else OFFLINE_ONLY)
    coupled = JOINT | (CAUSAL_ONLY if args.causal else {})
    joint = [START | dict(zip(coupled, values)) for values in itertools.product(*coupled.values())]
    cache: dict[tuple, np.ndarray] = {}
    load(args.annotations, args.features, args.causal)  # before the fork, so workers share one copy in memory
    with get_context("fork").Pool(args.workers) as pool:

        def evaluate(candidates: list[dict]) -> list[np.ndarray]:
            keys = [tuple(sorted(c.items())) for c in candidates]
            new = [k for k in dict.fromkeys(keys) if k not in cache]
            values = pool.map(score, [(k, n) for k in new for n in names], chunksize=1)
            for i, key in enumerate(new):
                cache[key] = np.array(values[i * len(names) : (i + 1) * len(names)])
            return [cache[k] for k in keys]

        def search(train: np.ndarray) -> tuple[dict, np.ndarray]:
            """Best settings for the videos in `train`, and their score on every video."""
            values = [scores[train].mean() for scores in evaluate(joint)]
            current = joint[int(np.argmax(values))]
            for _ in range(args.passes):
                before = dict(current)
                for key, options in grid.items():
                    candidates = [current] + [{**current, key: v} for v in options if v != current[key]]
                    scores = [s[train].mean() for s in evaluate(candidates)]
                    current = candidates[int(np.argmax(scores))]
                if current == before:
                    break
            return current, evaluate([current])[0]

        held_out = np.zeros(len(names))
        for held in sorted(set(classes)):
            test = classes == held
            settings, scores = search(~test)
            held_out[test] = scores[test]
            print(f"{held:<14} tuned {scores[~test].mean():.3f}  held-out {scores[test].mean():.3f}  {settings}", flush=True)
        settings, scores = search(np.ones(len(names), bool))
    print(f"held-out ST-IoU {held_out.mean():.3f} ({len(cache)} settings tried)")
    print(f"tuned on all videos {scores.mean():.3f}  {settings}")


if __name__ == "__main__":
    main()
