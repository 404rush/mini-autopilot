"""Where training pictures live and which ones are held back for scoring.

A data folder holds img/*.jpg and mask/*.png (class numbers 0..4, 255 = ignore).
comma10k, the simulator and hand-corrected frames all use this layout, so they
can be mixed freely.
"""
from pathlib import Path

IGNORE = 255


def list_pairs(folder, split):
    """comma10k's own rule: file names ending in 9 are never trained on."""
    folder = Path(folder)
    names = sorted(p.stem for p in (folder / "mask").glob("*.png"))
    if not names:
        raise SystemExit(f"no masks in {folder / 'mask'}. train.get_comma10k downloads comma10k, and train.own_frames finish fills it from corrected frames")
    keep = [n for n in names if n.endswith("9") == (split == "val")]
    return [(folder / "img" / f"{n}.jpg", folder / "mask" / f"{n}.png") for n in keep]
