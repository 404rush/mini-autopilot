"""Work out how the camera is mounted by watching the lane lines.

Tilt. Parallel lines on a flat road meet at one spot in the picture, the
vanishing point, and that spot is the direction the car is driving in. So: fit
a straight line through every piece of lane paint, over many frames, and find
the pixel that most of those lines pass through.

Height. Dashes slide towards the car exactly as fast as the car drives. If they
seem to come at 15 m/s while the car says 18, every distance is 18/15 too short
and the camera sits that much higher than assumed.

Drive on a mostly straight road for this. Bends pull single frames off, but
left and right bends cancel out over a minute or so.
"""
from dataclasses import replace

import cv2
import numpy as np

from pilot.config import LANE
from pilot.ground import aim_from_vanishing_point, ground_to_pixel


def paint_lines(mask, min_rows=8, noise=0.6):
    """Fit u = a + b * v to each blob of paint. Returns (a, b, covariance)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask == LANE).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        if h < min_rows:
            continue
        blob = labels[y : y + h, x : x + w] == i
        rows = np.nonzero(blob.any(1))[0]
        if blob.sum() / len(rows) > 0.12 * mask.shape[1]:
            continue  # a stop line or a zebra crossing
        first, last = blob[rows].argmax(1), blob.shape[1] - 1 - blob[rows][:, ::-1].argmax(1)
        u, v = x + (first + last + 1) / 2, y + rows + 0.5
        A = np.stack([np.ones_like(v), v], 1)
        fit, *_ = np.linalg.lstsq(A, u, rcond=None)
        wobble = np.sqrt(np.mean((A @ fit - u) ** 2))
        if wobble < 1.5:  # bent or ragged paint does not point anywhere
            out.append((*fit, np.linalg.inv(A.T @ A) * max(noise, wobble) ** 2))
    return out


def vanishing_point(lines, width, height):
    """The pixel most lines agree on. A line passes through (u, v) when
    u - b * v = a, which is linear, so this is weighted least squares with the
    disagreeing lines turned down on every round."""
    if len(lines) < 20:
        return None
    a, b = np.array([l[0] for l in lines]), np.array([l[1] for l in lines])
    cov = np.stack([l[2] for l in lines])
    centre, loose = np.array([width / 2, height / 2]), np.array([0.10 * width, 0.12 * height])
    p = centre.copy()
    for _ in range(30):
        sigma2 = cov[:, 0, 0] + 2 * p[1] * cov[:, 0, 1] + p[1] ** 2 * cov[:, 1, 1] + 1.0
        miss = p[0] - b * p[1] - a
        w = 1 / sigma2 / (1 + miss**2 / sigma2 / 4)
        A = np.stack([np.ones_like(b), -b], 1)
        lhs = (A * w[:, None]).T @ A + np.diag(1 / loose**2)
        new = np.linalg.solve(lhs, (A * w[:, None]).T @ a + centre / loose**2)
        done = np.abs(new - p).max() < 1e-3
        p = new
        if done:
            break
    return p


def mount_height(masks, speeds, cam, dt):
    """Metres from the road to the lens, or None if the dashes don't say.

    masks: one per frame, in order. speeds: m/s for the same frames. cam: the
    camera at the size of the masks, with its tilt already known.

    Take a strip of road along each side of the lane and note where it is
    painted: a barcode of dashes. A moment later the barcode has slid towards
    the car. Find the slide that lines the two up best, and compare it with the
    distance the car really drove.
    """
    step = 0.1  # metres per bar of the barcode
    X, across = np.arange(5, 25, step), np.arange(0.9, 2.3, 0.07)
    u, v = ground_to_pixel(cam, X[None, :, None], np.stack([across, -across])[:, None, :])
    u, v = np.clip(u.astype(int), 0, cam.width - 1), np.clip(v.astype(int), 0, cam.height - 1)
    # barcode[frame, side, bar]: 1 if any of the strip is painted there
    barcode = (np.asarray(masks)[:, v, u] == LANE).any(-1).astype(np.float32)
    barcode -= barcode.mean(-1, keepdims=True)  # a solid line now counts for nothing

    # Compare frames about 4.5 m of driving apart, whatever the speed.
    typical = np.median(speeds)
    if typical < 3:
        return None
    apart = max(1, round(4.5 / (typical * dt)))
    if len(masks) < apart + 100:
        return None
    then, now = barcode[:-apart], barcode[apart:]
    drove = np.convolve(speeds, np.ones(apart), "valid")[: len(then)] * dt
    use = (drove > 2) & (drove < 9)
    if use.sum() < 100:
        return None
    then, now, drove = then[use], now[use], drove[use]

    # match[frame, slide]: how well the barcodes agree after sliding that far
    slides = np.arange(140)
    match = np.stack([(then[..., s:] * now[..., : len(X) - s]).mean(-1).sum(-1) for s in slides], 1)
    # If the camera sat r times lower than assumed, everything would seem to
    # move r times as far. Try many r and keep the best over the whole drive.
    ratios = np.arange(0.6, 1.5, 0.005)
    frame = np.arange(len(drove))
    total = [match[frame, np.clip(np.rint(drove * r / step).astype(int), 0, slides[-1])].sum() for r in ratios]
    total = np.convolve(total, np.ones(7) / 7, "same")
    best = int(np.argmax(total))
    if total[best] <= 0 or best in (0, len(ratios) - 1):
        return None
    return cam.mount_height / ratios[best]


def calibrate(masks, cam, speeds=None, dt=0.05):
    """Fill in how the camera is mounted, from the masks of a drive.

    Returns None when there was too little lane paint to tell. The height is
    only worked out when `masks` are consecutive frames and `speeds` (m/s) has
    one value for each of them. Otherwise the height in `cam` is kept.
    """
    h, w = masks[0].shape
    small = cam.resized(w, h)
    spot = vanishing_point([line for mask in masks for line in paint_lines(mask)], w, h)
    if spot is None:
        return None
    small = aim_from_vanishing_point(small, *spot)
    if speeds is not None:
        height = mount_height(masks, np.asarray(speeds, float), small, dt)
        if height is not None:
            small = replace(small, mount_height=float(height))
    return replace(cam, pitch=small.pitch, yaw=small.yaw, mount_height=small.mount_height)
