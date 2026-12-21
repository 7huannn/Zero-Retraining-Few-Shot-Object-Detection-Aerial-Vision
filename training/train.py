"""Fine-tune YOLOE's visual prompting on synthetic drone episodes.

All objects of a batch are candidate prompts for every query image, so the model learns both to
localise a tiny object from an example and to stay silent for the other examples. The labelled
videos of data/train are never used here; they stay a clean test set (see evaluate.py).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from ultralytics import YOLOE
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules.head import YOLOEDetect
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy

from training.episodes import SIZE, EpisodeDataset, collate


def features(model, images: torch.Tensor) -> list[torch.Tensor]:
    """Run everything below the head."""
    outputs, x = [], images
    for module in model.model[:-1]:
        if module.f != -1:
            x = outputs[module.f] if isinstance(module.f, int) else [x if j == -1 else outputs[j] for j in module.f]
        x = module(x)
        outputs.append(x if module.i in model.save else None)
    return [outputs[j] for j in model.model[-1].f]


def predict(model, batch: dict) -> dict:
    """Score every query image against every prompt of the batch."""
    head, count = model.model[-1], len(batch["query"])
    maps = features(model, torch.cat([batch["query"], batch["prompt"]]))
    prompts = F.normalize(head.savpe([m[count:] for m in maps], batch["masks"]), dim=-1)  # [B, 1, D]
    prompts = prompts.transpose(0, 1).expand(count, -1, -1)
    return YOLOEDetect.forward_head(head, [*(m[:count] for m in maps), prompts], head.cv2, head.cv3, head.cv4)


def to_device(batch: dict, device: str) -> dict:
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    for key in ("query", "prompt"):
        batch[key] = batch[key].float() / 255
    return batch


@torch.no_grad()
def validate(model, loader, device: str) -> dict[str, float]:
    """AP of the top box over all (image, prompt) pairs: rewards localisation and silence."""
    model.eval()
    scores, correct, targets = [], [], 0
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device, enabled=device == "cuda"):
            output = predict(model, batch)
        decoded = YOLOEDetect._inference(model.model[-1], {k: v.float() if torch.is_tensor(v) else v for k, v in output.items()})
        boxes, confidence = xywh2xyxy(decoded[:, :4].transpose(1, 2)), decoded[:, 4:]
        top, where = confidence.max(-1)  # [B images, B prompts]
        truth = xywh2xyxy(batch["bboxes"]) * SIZE
        for i in range(len(top)):
            mine = truth[batch["batch_idx"] == i]
            targets += len(mine) > 0
            for j in range(len(top)):
                hit = False
                if i == j and len(mine):
                    box = boxes[i, where[i, j]]
                    wh = (torch.minimum(box[2:], mine[:, 2:]) - torch.maximum(box[:2], mine[:, :2])).clamp(0)
                    inter = wh.prod(-1)
                    union = (box[2:] - box[:2]).prod() + (mine[:, 2:] - mine[:, :2]).prod(-1) - inter
                    hit = bool((inter / union).max() >= 0.5)
                scores.append(float(top[i, j]))
                correct.append(hit)
    order = np.argsort(-np.array(scores))
    hits = np.array(correct)[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return {"ap": float((precision * hits).sum() / max(1, targets)), "top1": float(hits.sum() / max(1, targets))}


def set_train_mode(model) -> None:
    """Train weights but keep pretrained BatchNorm statistics (batches are small and synthetic)."""
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()


def export(model, classes: int, path: Path) -> None:
    """Write a checkpoint that `YOLOE(path)` can load."""
    clean = copy.deepcopy(model).float()
    clean.model[-1].nc = classes
    clean.half().eval()
    partial = path.with_suffix(".partial")
    torch.save({"model": clean, "train_args": {"task": "segment"}, "epoch": -1}, partial)
    partial.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-split", default="train2017:train", help="COCO split:VisDrone split")
    parser.add_argument("--val-split", default="val2017:val")
    parser.add_argument("--weights", default="models/yoloe-11l-seg.pt")
    parser.add_argument("--output", type=Path, default=Path("result/finetune"))
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.2)
    parser.add_argument("--val-every", type=int, default=1500)
    parser.add_argument("--val-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLOE(args.weights).model.to(device).float()
    model.args = get_cfg(overrides={"task": "segment"})  # loss gains
    head = model.model[-1]
    classes = head.nc
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    skip = ("reprta", "proto", "cv5", "dfl")  # text branch, masks and the fixed DFL kernel are unused
    groups = {"head": [], "body": []}
    for name, parameter in model.named_parameters():
        if any(f".{s}" in name for s in skip):
            parameter.requires_grad_(False)
        else:
            groups["head" if name.startswith(f"model.{head.i}.") else "body"].append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": groups["head"], "scale": 1.0}, {"params": groups["body"], "scale": args.backbone_lr_scale}],
        lr=args.lr, weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    criterion = v8DetectionLoss(model)

    step, best = 0, -1.0
    resume = args.output / "last_state.pt"
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]
        print(f"[train] resumed at step {step}, best AP {best:.4f}", flush=True)

    def dataset(split: str, length: int, seed: int) -> EpisodeDataset:
        coco, drone = split.split(":")
        return EpisodeDataset(args.data / f"cutouts_{coco}.pkl", args.data / f"backgrounds_{drone}.pkl", length, seed)

    remaining = (args.steps - step) * args.batch
    train = DataLoader(
        dataset(args.train_split, max(remaining, 1), seed=1 + step), args.batch, num_workers=args.workers,
        collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=False,
    )
    val = DataLoader(dataset(args.val_split, args.val_size, seed=0), 16, num_workers=min(4, args.workers), collate_fn=collate)

    def check(at: int) -> None:
        nonlocal best
        metrics = validate(ema, val, device)
        print(f"[val] step {at} AP {metrics['ap']:.4f} top1 {metrics['top1']:.4f}", flush=True)
        with (args.output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps({"step": at, **metrics}) + "\n")
        if metrics["ap"] > best:
            best = metrics["ap"]
            if at:  # step 0 is the pretrained model, the score to beat
                export(ema, classes, args.output / "best.pt")

    if step == 0:
        check(0)
    set_train_mode(model)
    started, running = time.time(), []
    for batch in train:
        if step >= args.steps:
            break
        ratio = min(1.0, (step + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * group["scale"] * ratio
        batch = to_device(batch, device)
        with torch.autocast(device, enabled=device == "cuda"):
            output = predict(model, batch)
        output = {k: v.float() if torch.is_tensor(v) else v for k, v in output.items()}
        count = output["scores"].shape[1]
        criterion.nc, criterion.no = count, count + criterion.reg_max * 4
        criterion.assigner.num_classes = count
        loss = criterion(output, batch)[0].sum() / len(batch["query"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for g in groups.values() for p in g], 10.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        decay = 0.9995 * (1 - math.exp(-step / 1000))
        with torch.no_grad():
            for average, current in zip(ema.parameters(), model.parameters()):
                average.lerp_(current, 1 - decay)
        running.append(loss.item())
        if step % 50 == 0:
            print(f"[train] step {step}/{args.steps} loss {np.mean(running[-50:]):.3f} {(time.time() - started) / len(running):.2f} s/step", flush=True)
        if step % args.val_every == 0 or step == args.steps:
            check(step)
            set_train_mode(model)
            partial = resume.with_suffix(".partial")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "best": best}, partial)
            partial.replace(resume)
    print(f"[train] DONE best AP {best:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
