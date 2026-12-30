"""Train the segmentation network.

    python -m train.train --data data/comma10k data/sim --epochs 20 --out runs/first

Runs on a GPU when there is one. On a CPU, use far fewer epochs: the starter
weights saw every picture about 1.7 times, which took an hour on two cores.

To teach the starter weights a new kind of road from a few corrected frames
(see own_frames.py), start from them and keep the old photos in the mix, or
the network forgets what it knew:

    python -m train.train --data data/comma10k --own data/mine --start-from weights/road-seg-s.pt --lr 5e-4 --epochs 0.3
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from pilot.config import CLASSES, LANE, MOVABLE
from train.dataset import RoadScenes
from train.files import IGNORE, list_pairs
from train.model import UNet

# Lane paint is about 0.6% of the pixels in comma10k. A network that never finds
# any is still 99.4% right by plain pixel count, so rare classes weigh more here.
CLASS_WEIGHTS = [1.0, 4.0, 1.0, 2.0, 1.0]


def loss_fn(logits, target, weights, dice=0.5):
    ce = F.cross_entropy(logits, target, weight=weights, ignore_index=IGNORE)
    if dice == 0:
        return ce
    # Dice looks at overlap, which is close to the IoU we care about. It is
    # added for the two classes that are small and matter most.
    prob, seen, score = logits.softmax(1), target != IGNORE, 0.0
    for c in (LANE, MOVABLE):
        p, truth = prob[:, c] * seen, target == c
        score = score + (2 * (p * truth).sum() + 1) / (p.sum() + truth.sum() + 1)
    return ce + dice * (1 - score / 2)


@torch.no_grad()
def evaluate(net, loader, device, amp):
    """IoU for each class: right pixels / (right + false alarms + missed)."""
    net.eval()
    n = len(CLASSES)
    counts, ce, pixels = torch.zeros(n, n, dtype=torch.long), 0.0, 0
    for x, y in loader:
        with amp():
            logits = net(x.to(device, memory_format=torch.channels_last)).float().cpu()
        ok = y != IGNORE
        ce += F.cross_entropy(logits, y, ignore_index=IGNORE, reduction="sum").item()
        pixels += int(ok.sum())
        counts += torch.bincount(y[ok] * n + logits.argmax(1)[ok], minlength=n * n).view(n, n)
    hit = counts.diag().float()
    iou = hit / (counts.sum(0) + counts.sum(1) - hit).clamp(min=1)
    return {"iou": dict(zip(CLASSES, iou.tolist())), "mean_iou": iou.mean().item(),
            "accuracy": (hit.sum() / counts.sum()).item(), "cross_entropy": ce / max(pixels, 1),
            "share_of_pixels": dict(zip(CLASSES, (counts.sum(1) / counts.sum()).tolist()))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="one or more folders with img/ and mask/")
    ap.add_argument("--own", help="a small folder made with own_frames, repeated until it fills a quarter of the training")
    ap.add_argument("--out", type=Path, default=Path("runs/latest"))
    ap.add_argument("--encoder", default="mobilenetv3_large_100", help="any timm model that supports features_only")
    ap.add_argument("--encoder-file", help="ImageNet weights from a local file")
    ap.add_argument("--start-from", help="continue from an earlier best.pt or last.pt")
    ap.add_argument("--size", type=int, nargs=2, default=(384, 288), metavar=("W", "H"), help="multiples of 32")
    ap.add_argument("--epochs", type=float, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--plain-loss", action="store_true", help="unweighted cross entropy only, for comparison")
    ap.add_argument("--max-val", type=int, default=0, help="score on at most this many images")
    ap.add_argument("--checks", type=int, default=0, help="how many times to score during training (default: every epoch)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Older cards such as Colab's T4 have no bfloat16, so they use float16,
    # which needs its loss scaled up to stop small gradients turning into 0.
    half = torch.bfloat16 if device == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    amp = lambda: torch.autocast(device, dtype=half, enabled=device == "cuda")
    scaler = torch.amp.GradScaler(device, enabled=half == torch.float16)
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = [p for d in args.data for p in list_pairs(d, "train")]
    if args.own:
        own = list_pairs(args.own, "train")
        if not own:
            raise SystemExit(f"every picture in {args.own} is held out for scoring. Pick some from another drive without --held-out")
        pairs += own * max(1, round(len(pairs) / 3 / len(own)))
    train_set = RoadScenes(pairs, tuple(args.size), augment=True, seed=args.seed)
    loader = lambda ds, **k: DataLoader(ds, args.batch, num_workers=args.workers, pin_memory=device == "cuda", **k)
    val = {}
    for d in args.data:
        ds = RoadScenes(list_pairs(d, "val"), tuple(args.size))
        if args.max_val and len(ds) > args.max_val:
            ds = Subset(ds, np.linspace(0, len(ds) - 1, args.max_val).astype(int).tolist())
        if len(ds):
            val[Path(d).name] = loader(ds)
    if not val:
        raise SystemExit("none of the pictures are held back for scoring (names ending in 9)")

    net = UNet(args.encoder, encoder_file=args.encoder_file, pretrained=not args.start_from)
    if args.start_from:
        net.load_state_dict(torch.load(args.start_from, map_location="cpu", weights_only=True)["net"])
    net = net.to(device, memory_format=torch.channels_last)
    average = copy.deepcopy(net).eval()  # a running average of the weights scores better than any single step
    # The encoder already knows a lot from ImageNet, so it learns more gently.
    groups = [{"params": [p for p in part if (p.ndim > 1) == big], "lr": args.lr * k, "weight_decay": 0.02 * big}
              for part, k in ((list(net.encoder.parameters()), 0.35), (list(net.ups.parameters()) + list(net.head.parameters()), 1.0))
              for big in (True, False)]
    opt = torch.optim.AdamW(groups)
    per_epoch = len(train_set) // args.batch
    if per_epoch == 0:
        raise SystemExit(f"{len(train_set)} training pictures are not enough for one batch of {args.batch}. Lower --batch")
    steps = max(1, int(per_epoch * args.epochs))
    warm = max(1, min(200, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * (0.5 + 0.5 * math.cos(math.pi * min(1, i / steps))) + 1e-3)
    weights = torch.tensor([1.0] * 5 if args.plain_loss else CLASS_WEIGHTS, device=device)
    check_every = max(1, steps // args.checks) if args.checks else per_epoch

    print(f"{len(train_set)} training images, {steps} steps of {args.batch}, on {device}", flush=True)
    step, epoch, start, best, running = 0, 0, time.time(), -1.0, []
    while step < steps:
        train_set.epoch = epoch
        for x, y in loader(train_set, shuffle=True, drop_last=True):
            net.train()
            x, y = x.to(device, memory_format=torch.channels_last, non_blocking=True), y.to(device, non_blocking=True)
            with amp():
                logits = net(x)
            loss = loss_fn(logits.float(), y, weights, 0 if args.plain_loss else 0.5)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running.append(loss.item())
            keep = min(0.998, (step + 1) / (step + 10))
            with torch.no_grad():
                for a, b in zip(average.state_dict().values(), net.state_dict().values()):
                    a.lerp_(b, 1 - keep) if a.is_floating_point() else a.copy_(b)
            if step % 25 == 0:
                rate = step * args.batch / (time.time() - start)
                print(f"step {step}/{steps}  loss {np.mean(running[-25:]):.3f}  {rate:.1f} img/s", flush=True)
            if step % check_every == 0 or step == steps:
                # Save before scoring, so a crash or a Colab timeout costs little.
                weights_now = {"net": average.state_dict(), "encoder": args.encoder, "size": list(args.size)}
                torch.save(weights_now, args.out / "last.pt")
                scores = {name: evaluate(average, dl, device, amp) for name, dl in val.items()}
                first = next(iter(scores.values()))
                for name, s in scores.items():
                    print(f"  {name}: mean IoU {s['mean_iou']:.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in s["iou"].items()) + f"  ce {s['cross_entropy']:.4f}", flush=True)
                if first["mean_iou"] > best:
                    best = first["mean_iou"]
                    torch.save(weights_now, args.out / "best.pt")
                (args.out / "scores.json").write_text(json.dumps({"step": step, "minutes": (time.time() - start) / 60, "scores": scores}, indent=1))
            if step >= steps:
                break
        epoch += 1
    print(f"done in {(time.time() - start) / 60:.1f} minutes, best mean IoU {best:.3f}, saved to {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
