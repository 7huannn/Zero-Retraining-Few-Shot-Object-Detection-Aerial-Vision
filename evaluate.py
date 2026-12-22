"""Score cached features or a submission against data/train annotations.

ST-IoU of a video = sum of IoU over frames where both boxes exist / number of frames where either exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = ("st_iou", "recall", "precision", "false_alarm")


def load_boxes(path: str | Path, key: str) -> dict[str, dict[int, tuple[float, ...]]]:
    """Read annotations (key='annotations') or a submission (key='detections')."""
    videos = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        v["video_id"]: {b["frame"]: (b["x1"], b["y1"], b["x2"], b["y2"]) for s in v[key] for b in s["bboxes"]}
        for v in videos
    }


def iou(a: tuple, b: tuple) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def score_video(predicted: dict[int, tuple], truth: dict[int, tuple], num_frames: int) -> dict[str, float]:
    """`recall`/`precision` count IoU >= 0.3; `false_alarm` = share of target-free frames with a box."""
    overlaps = [iou(predicted[f], truth[f]) for f in predicted if f in truth]
    hits = sum(o >= 0.3 for o in overlaps)
    return {
        "st_iou": sum(overlaps) / max(1, len(set(predicted) | set(truth))),
        "recall": hits / max(1, len(truth)),
        "precision": hits / max(1, len(predicted)),
        "false_alarm": sum(f not in truth for f in predicted) / max(1, num_frames - len(truth)),
    }


def print_table(rows: dict[str, dict[str, float]]) -> None:
    print(f"{'video':<18}" + "".join(f"{m:>12}" for m in METRICS))
    for name, row in rows.items():
        print(f"{name:<18}" + "".join(f"{row[m]:>12.3f}" for m in METRICS))
    print(f"{'MEAN':<18}" + "".join(f"{np.mean([r[m] for r in rows.values()]):>12.3f}" for m in METRICS))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", default="data/train/annotations/annotations.json")
    parser.add_argument("--submission", help="Score this JSON; default: re-track the cached features")
    parser.add_argument("--features", type=Path, default=Path("preprocessed_data/train"), help="Use features extracted with --detect-every 2 for --causal")
    parser.add_argument("--causal", action="store_true", help="Track the features like stream.py, past frames only")
    args = parser.parse_args()
    if args.causal and args.submission:
        parser.error("--causal re-tracks cached features; it cannot be combined with --submission")

    from src.pipeline.config import PipelineConfig
    from src.pipeline.extract import VideoFeatures
    from src.pipeline.tracker import track_video, track_video_causal

    truth, rows = load_boxes(args.annotations, "annotations"), {}
    config = PipelineConfig.realtime(device="cpu") if args.causal else PipelineConfig(device="cpu")
    track = track_video_causal if args.causal else track_video
    submission = load_boxes(args.submission, "detections") if args.submission else None
    for name in sorted(truth):
        path = args.features / f"{name}.npz"
        if not path.exists():
            print(f"[evaluate] no cached features for {name}, skipped")
            continue
        features = VideoFeatures.load(path)
        if submission is not None:
            predicted = submission.get(name, {})
        else:
            predicted = {f: tuple(np.rint(b)) for f, (b, _) in track(features, config).items()}
        rows[name] = score_video(predicted, truth[name], len(features.motion))
    if not rows:
        raise SystemExit("Nothing to evaluate: run predict.py on data/train first.")
    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
