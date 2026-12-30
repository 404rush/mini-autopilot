"""Score a model file on photos it has never seen.

    python -m train.evaluate --data data/comma10k

Needs only requirements.txt and the photos (python -m train.get_comma10k).
Uses comma10k's own held-out set (file names ending in 9). The mask is scaled
up to the size of the hand-made label before comparing, so a small network does
not get an easier exam. Dark photos are also scored on their own, because an
average over mostly daylight photos hides how bad the nights are.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pilot.config import CLASSES, crop_box
from pilot.segment import Segmenter
from train.files import IGNORE, list_pairs


def iou(counts):
    hit = np.diag(counts).astype(float)
    return hit / np.maximum(counts.sum(0) + counts.sum(1) - hit, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/comma10k"))
    ap.add_argument("--model", default="weights/road-seg-s.onnx")
    ap.add_argument("--dark", type=float, default=45, help="photos with a mean brightness under this count as dark (0-255)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    eyes, n = Segmenter(args.model), len(CLASSES)
    groups = {"all": np.zeros((n, n), np.int64), "dark": np.zeros((n, n), np.int64), "bright": np.zeros((n, n), np.int64)}
    photos = dict.fromkeys(groups, 0)
    pairs = list_pairs(args.data, "val")
    if not pairs:
        raise SystemExit(f"none of the pictures in {args.data} are held back for scoring (names ending in 9)")
    for img_path, mask_path in pairs:
        frame = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        x, y, w, h = crop_box(*truth.shape[::-1], eyes.size)  # the part of the photo the network saw
        truth = truth[y : y + h, x : x + w]
        guess = cv2.resize(eyes(frame), (w, h), interpolation=cv2.INTER_NEAREST)
        ok = truth != IGNORE
        counts = np.bincount(truth[ok].astype(np.int64) * n + guess[ok], minlength=n * n).reshape(n, n)
        # Judge brightness by the scene, not by the dashboard at the bottom.
        light = "dark" if cv2.cvtColor(frame[: int(0.75 * len(frame))], cv2.COLOR_RGB2GRAY).mean() < args.dark else "bright"
        for g in ("all", light):
            groups[g] += counts
            photos[g] += 1

    print(f"{'':<8}{'photos':>8}{'mean IoU':>10}" + "".join(f"{c:>12}" for c in CLASSES))
    report = {}
    for g, counts in groups.items():
        if photos[g]:
            each = iou(counts)
            report[g] = {"photos": photos[g], "mean_iou": float(each.mean()), "iou": dict(zip(CLASSES, each.round(4).tolist())),
                         "share_of_pixels": dict(zip(CLASSES, (counts.sum(1) / counts.sum()).round(4).tolist()))}
            print(f"{g:<8}{photos[g]:>8}{each.mean():>10.3f}" + "".join(f"{v:>12.3f}" for v in each))
    print("share of pixels: " + ", ".join(f"{c} {100 * s:.1f}%" for c, s in report["all"]["share_of_pixels"].items()))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
