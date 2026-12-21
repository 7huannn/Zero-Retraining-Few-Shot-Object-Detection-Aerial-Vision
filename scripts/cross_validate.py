"""Leave-one-class-out estimate: tune on the other classes from scratch, score on the held-out one.

Coordinate search over the tracking parameters on cached features (CPU only, several minutes).
"""

import argparse
import sys
from dataclasses import replace
from multiprocessing import Pool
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
}
GRID = {
    "accept_score": [8, 12, 14, 16, 18], "accept_margin": [3, 5, 8], "match_weight": [20, 30, 40],
    "start_score": [0, 4, 8, 10], "link_threshold": [0.1, 0.2, 0.3, 0.4], "max_gap": [5, 10, 25, 50],
    "min_hits": [2, 3, 4], "self_weight": [0, 3, 5, 10], "length_weight": [0, 0.5, 1],
}
OFFLINE_ONLY = {"smoothing": [0.5, 0.7, 0.9], "extend": [2, 4, 8, 12]}


def init(annotations: str, features: Path, causal: bool) -> None:
    global TRUTH, FEATURES, TRACK
    TRUTH, TRACK = load_boxes(annotations, "annotations"), track_video_causal if causal else track_video
    FEATURES = {name: VideoFeatures.load(features / f"{name}.npz") for name in TRUTH}


def score(job: tuple) -> float:
    values, name = job
    result = TRACK(FEATURES[name], replace(PipelineConfig(device="cpu"), **dict(values)))
    boxes = {f: tuple(np.rint(b)) for f, (b, _) in result.items()}
    return score_video(boxes, TRUTH[name], len(FEATURES[name].motion))["st_iou"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/train/annotations/annotations.json")
    parser.add_argument("--features", type=Path, default=Path("preprocessed_data/train"))
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    names = sorted(load_boxes(args.annotations, "annotations"))
    classes = np.array([n.rsplit("_", 1)[0] for n in names])
    grid = GRID if args.causal else GRID | OFFLINE_ONLY
    cache: dict[tuple, np.ndarray] = {}
    with Pool(args.workers, init, (args.annotations, args.features, args.causal)) as pool:

        def evaluate(candidates: list[dict]) -> list[np.ndarray]:
            keys = [tuple(sorted(c.items())) for c in candidates]
            new = [k for k in dict.fromkeys(keys) if k not in cache]
            values = pool.map(score, [(k, n) for k in new for n in names], chunksize=1)
            for i, key in enumerate(new):
                cache[key] = np.array(values[i * len(names) : (i + 1) * len(names)])
            return [cache[k] for k in keys]

        held_out = np.zeros(len(names))
        for held in sorted(set(classes)):
            train, current = classes != held, dict(START)
            for _ in range(args.passes):
                before = dict(current)
                for key, options in grid.items():
                    candidates = [current] + [{**current, key: v} for v in options if v != current[key]]
                    scores = [s[train].mean() for s in evaluate(candidates)]
                    current = candidates[int(np.argmax(scores))]
                if current == before:
                    break
            held_out[~train] = evaluate([current])[0][~train]
            print(f"{held:<14} tuned {evaluate([current])[0][train].mean():.3f}  held-out {held_out[~train].mean():.3f}  {current}", flush=True)
    print(f"held-out ST-IoU {held_out.mean():.3f} ({len(cache)} settings tried)")


if __name__ == "__main__":
    main()
