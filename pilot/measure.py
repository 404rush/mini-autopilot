"""Click on the road in a picture and read how far away that spot is.

    python -m pilot.measure frame.jpg --field-of-view 65 --mount-height 1.39 --tilt 3.8 0.9
    python -m pilot.measure frame.jpg --focal 910 --tilt 3.8 0.9 --at 582 520

This is how to find out whether a calibration can be trusted: put something on
the ground at a distance measured with a tape, film it, and click where it
touches the ground. pilot.video prints the tilt and height it worked out. A
video works in place of a picture, in which case the first frame is used.
"""
import argparse

import cv2
import numpy as np

from pilot.config import Camera, focal_length
from pilot.ground import pixel_to_ground


def describe(cam, u, v):
    X, Y = (float(a) for a in pixel_to_ground(cam, u, v))
    if not np.isfinite(X):
        return "that is above the horizon"
    return f"{X - cam.forward:.1f} m ahead of the lens, {abs(Y):.1f} m to the {'left' if Y > 0 else 'right'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picture")
    lens = ap.add_mutually_exclusive_group(required=True)
    lens.add_argument("--field-of-view", type=float, help="horizontal, in degrees")
    lens.add_argument("--focal", type=float, help="in pixels, at the picture's full width")
    ap.add_argument("--mount-height", type=float, default=1.22)
    ap.add_argument("--tilt", type=float, nargs=2, default=(0.0, 0.0), metavar=("DOWN", "LEFT"), help="degrees")
    ap.add_argument("--at", type=float, nargs=2, metavar=("COLUMN", "ROW"), help="a pixel, in place of clicking")
    args = ap.parse_args()

    picture = cv2.imread(args.picture)
    if picture is None:
        ok, picture = cv2.VideoCapture(args.picture).read()
        if not ok:
            raise SystemExit(f"cannot open {args.picture}")
    h, w = picture.shape[:2]
    focal = args.focal or focal_length(w, args.field_of_view)
    cam = Camera(w, h, focal, args.mount_height, *np.radians(args.tilt))
    if args.at:
        print(describe(cam, *args.at))
        return

    def click(event, u, v, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(describe(cam, u, v), flush=True)
            cv2.circle(picture, (u, v), 5, (60, 60, 250), -1, cv2.LINE_AA)
            cv2.imshow("click the road, q quits", picture)

    cv2.imshow("click the road, q quits", picture)
    cv2.setMouseCallback("click the road, q quits", click)
    while cv2.waitKey(50) != ord("q"):
        pass


if __name__ == "__main__":
    main()
