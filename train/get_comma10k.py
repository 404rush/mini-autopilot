"""Download comma10k and keep a half-size copy.

The full dataset is about 7 GB of PNGs. Training happens at 384x288 or so,
so this script fetches each image, halves it to 582x437, saves it as JPEG and
throws the original away. The result is under 1 GB.

    python -m train.get_comma10k --out data/comma10k            # everything
    python -m train.get_comma10k --out data/comma10k --limit 1500

If it stops halfway, run it again. It carries on where it left off.

comma10k is MIT licensed: https://github.com/commaai/comma10k
"""
import argparse
import random
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

RAW = "https://raw.githubusercontent.com/commaai/comma10k/master/"
SIZE = (582, 437)  # width, height

# Colours used in the comma10k masks, in the order the network predicts them.
CLASSES = ["road", "lane", "undrivable", "movable", "my_car"]
COLOURS = np.array(
    [[0x40, 0x20, 0x20], [0xFF, 0x00, 0x00], [0x80, 0x80, 0x60], [0x00, 0xFF, 0x66], [0xCC, 0x00, 0xFF]],
    np.int32,
)


def colour_to_class(mask_rgb):
    """Turn a colour mask into class numbers 0..4 (nearest colour wins)."""
    flat = mask_rgb.reshape(-1, 3).astype(np.int32)
    # Only a handful of colours exist in a mask, so match each unique colour once.
    codes = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    unique, inverse = np.unique(codes, return_inverse=True)
    rgb = np.stack([unique >> 16, (unique >> 8) & 255, unique & 255], 1)
    nearest = ((rgb[:, None] - COLOURS[None]) ** 2).sum(-1).argmin(1)
    return nearest[inverse].reshape(mask_rgb.shape[:2]).astype(np.uint8)


def fetch(url, tries=8):
    for attempt in range(tries):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except OSError as problem:  # GitHub answers 429 when it is asked too often
            if attempt == tries - 1 or getattr(problem, "code", 0) == 404:
                raise
            time.sleep(min(60, 2**attempt + random.random()))


def one(job):
    name, out = job
    img_path, mask_path = out / "img" / (name + ".jpg"), out / "mask" / (name + ".png")
    if img_path.exists() and mask_path.exists():
        return 0
    img = fetch(f"{RAW}imgs/{name}.png")
    mask = colour_to_class(cv2.cvtColor(fetch(f"{RAW}masks/{name}.png"), cv2.COLOR_BGR2RGB))
    img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, SIZE, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(mask_path), mask)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/comma10k"))
    ap.add_argument("--limit", type=int, default=0, help="only this many images (0 = all)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    listing = urllib.request.urlopen(RAW + "files_trainable", timeout=60).read().decode().split()
    names = sorted(Path(f).stem for f in listing if f.startswith("masks/"))
    if args.limit:
        names = random.Random(0).sample(names, min(args.limit, len(names)))

    for sub in ("img", "mask"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(one, [(n, args.out) for n in names], chunksize=4), 1):
            if i % 250 == 0 or i == len(names):
                print(f"{i}/{len(names)} images, {i / (time.time() - start):.1f} per second", flush=True)


if __name__ == "__main__":
    main()
