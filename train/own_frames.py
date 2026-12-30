"""Turn a recorded drive into training pictures, with the network's help.

    python -m train.own_frames pick drive.mp4 --out data/mine --count 30
    ... correct the files in data/mine/paint with a paint program ...
    python -m train.own_frames finish data/mine

`pick` looks for the frames that the network finds hardest and saves each one
with the network's own mask, drawn in comma10k's colours. Correcting a mask is
far quicker than starting from an empty one. Use the pencil tool (hard edges,
no smoothing) and only these colours:

    #402020 road     #FF0000 lane paint     #808060 undrivable
    #00FF66 vehicles, people and animals    #CC00FF own car

`finish` turns the colours into class numbers, ready for train.train.

Keep one whole drive for scoring and pass --held-out when picking from it.
Frames of the same drive look alike, so splitting a single drive in two would
make the score look better than it is.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from pilot.config import fit
from pilot.segment import Segmenter
from pilot.video import frames_of, open_video
from train.get_comma10k import COLOURS, colour_to_class


def doubt(eyes, frame):
    """How much the network disagrees with itself when the picture is mirrored.
    Where it is sure, both answers are the same."""
    return float((eyes(frame) != eyes(frame[:, ::-1].copy())[:, ::-1]).mean())


def pick(video, out, count, held_out, model):
    w, h, fps, total = open_video(video)
    eyes, candidates = Segmenter(model), []
    for i, frame in enumerate(frames_of(video)):
        if i % max(1, round(fps)) == 0:  # one picture a second is plenty to choose from
            small = fit(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), eyes.size)
            candidates.append((doubt(eyes, small), i))
    chosen = []
    for score, i in sorted(candidates, reverse=True):
        if len(chosen) < count and all(abs(i - j) >= 2 * fps for j in chosen):  # no near twins
            chosen.append(i)
    for sub in ("img", "paint", "mask"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames_of(video)):
        if i in chosen:
            # 4:3, like the network and comma10k. The last digit decides the
            # split, see train/files.py.
            picture = fit(frame, (1164, 873))
            name = f"{Path(video).stem}_{i:06d}_{9 if held_out else 0}"
            mask = cv2.resize(eyes(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)), (1164, 873), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / "img" / f"{name}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "paint" / f"{name}.png"), COLOURS[mask][..., ::-1].astype(np.uint8))
    print(f"{len(chosen)} frames saved in {out}. Correct the pictures in {out / 'paint'}, then run finish")


def finish(folder):
    paints = sorted((folder / "paint").glob("*.png"))
    if not paints:
        raise SystemExit(f"no pictures in {folder / 'paint'}")
    for path in paints:
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        stray = 1 - (rgb[:, :, None] == COLOURS[None, None]).all(-1).any(-1).mean()
        if stray > 0.01:
            print(f"{path.name}: {100 * stray:.0f}% of the pixels are none of the five colours. Was it a soft brush?")
        cv2.imwrite(str(folder / "mask" / path.name), colour_to_class(rgb))
    print(f"{len(paints)} masks ready in {folder / 'mask'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    step = ap.add_subparsers(dest="step", required=True)
    p = step.add_parser("pick", help="choose hard frames and draft their masks")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/mine"))
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--held-out", action="store_true", help="this drive is for scoring, never for training")
    p.add_argument("--model", default="weights/road-seg-s.onnx")
    f = step.add_parser("finish", help="turn corrected masks into training data")
    f.add_argument("folder", type=Path)
    args = ap.parse_args()
    if args.step == "pick":
        pick(args.video, args.out, args.count, args.held_out, args.model)
    else:
        finish(args.folder)


if __name__ == "__main__":
    main()
