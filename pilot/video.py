"""Shadow mode: run the pilot on a recorded video and see what it would do.

    python -m pilot.video drive.mp4 --focal 910 --mount-height 1.22 --out annotated.mp4
    python -m pilot.video drive.mp4 --field-of-view 65 --speed speeds.txt

Nothing here can move a car. It reads a file and writes a file.

--focal is the focal length in pixels at the video's full width. If only the
horizontal field of view is known, give that instead. The tilt of the camera is
worked out from the lane lines. Very wide action cameras bend straight lines,
so their footage has to be undistorted first.

--speed takes a number, or a text file with one speed per line (a GPS logger
app writes one a second), spread evenly over the video. With real speeds the
height of the camera is worked out too, and distances become much better.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from pilot.calibrate import calibrate
from pilot.config import Camera, Config, focal_length
from pilot.draw import Dashboard
from pilot.driver import Driver
from pilot.segment import Segmenter


def open_video(path):
    """Width, height, pictures per second and number of pictures."""
    video = cv2.VideoCapture(str(path))
    if not Path(path).exists() or not video.isOpened():
        raise SystemExit(f"cannot open {path}")
    w, h, fps, count = (video.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT))
    if not count > 0:  # raw .hevc files don't say, so count them
        count = 0
        while video.grab():
            count += 1
    video.release()
    if not count:
        raise SystemExit(f"{path} has no pictures in it")
    return int(w), int(h), fps if 1 <= fps <= 240 else 20.0, int(count)


def frames_of(path, limit=None):
    """Yield BGR frames from a video file."""
    video, i = cv2.VideoCapture(str(path)), 0
    if not video.isOpened():
        raise SystemExit(f"cannot open {path}")
    while limit is None or i < limit:
        ok, frame = video.read()
        if not ok:
            break
        yield frame
        i += 1
    video.release()


class VideoFile:
    """Writes pictures to an .mp4, and says so if that is not possible."""

    def __init__(self, path, fps):
        self.path, self.fps, self.file = Path(path), fps, None
        if self.path.suffix.lower() != ".mp4":
            raise SystemExit(f"the video has to end in .mp4, not {self.path.name}")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, picture):
        if self.file is None:
            self.file = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, picture.shape[1::-1])
            if not self.file.isOpened():
                raise SystemExit(f"cannot write {self.path}")
        self.file.write(picture)

    def close(self):
        if self.file is not None:
            self.file.release()
            print(f"saved {self.path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--focal", type=float)
    ap.add_argument("--field-of-view", type=float, help="horizontal, in degrees")
    ap.add_argument("--mount-height", type=float, default=1.22, help="lens above the road, metres")
    ap.add_argument("--tilt", type=float, nargs=2, metavar=("DOWN", "LEFT"), help="camera tilt in degrees, if it is already known")
    ap.add_argument("--speed", default="40", help="km/h, or a file with one value per line")
    ap.add_argument("--right-hand-traffic", action="store_true", help="the video is from a country that drives on the right")
    ap.add_argument("--model", default="weights/road-seg-s.onnx")
    ap.add_argument("--out", type=Path, default=Path("annotated.mp4"))
    args = ap.parse_args()

    w, h, fps, count = open_video(args.video)
    if args.focal is None and args.field_of_view is None:
        raise SystemExit("give --focal or --field-of-view, otherwise pixels cannot be turned into metres")
    cam = Camera(w, h, args.focal or focal_length(w, args.field_of_view), args.mount_height)
    print(f"focal length: {cam.focal:.0f} pixels")

    logged = Path(args.speed).exists()
    if logged:
        log = np.loadtxt(args.speed, delimiter=",", ndmin=1) / 3.6
        speeds = np.interp(np.linspace(0, 1, count), np.linspace(0, 1, len(log)), log)
    else:
        try:
            speeds = np.full(count, float(args.speed) / 3.6)
        except ValueError:
            raise SystemExit(f"--speed is neither a number nor a file: {args.speed}")

    eyes, out = Segmenter(args.model), VideoFile(args.out, fps)
    if args.tilt:
        cam = replace(cam, pitch=np.radians(args.tilt[0]), yaw=np.radians(args.tilt[1]))
    else:
        warm_up = int(min(count, 90 * fps))  # a minute and a half is enough
        print(f"calibrating on the first {warm_up / fps:.0f} seconds")
        masks = [eyes(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_of(args.video, limit=warm_up)]
        found = calibrate(masks, cam, speeds[: len(masks)] if logged else None, 1 / fps)
        if found is None:
            print("not enough lane paint to work out the camera tilt, so it is assumed to be level. Distances may be far off")
        else:
            measured = "measured" if found.mount_height != cam.mount_height else "assumed, not measured"
            cam = found
            print(f"camera tilt: {np.degrees(cam.pitch):.2f} degrees down, {np.degrees(cam.yaw):.2f} left (measured)")
            print(f"camera height: {cam.mount_height:.2f} m ({measured})")

    cfg = Config(camera=cam, set_speed=float(speeds.max()), keep_left=not args.right_hand_traffic)
    driver, board = Driver(cfg, eyes), Dashboard(cfg, title=args.video.name)
    for frame, speed in zip(frames_of(args.video), speeds):
        cmd = driver.step(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), float(speed), dt=1 / fps)
        out.write(board.draw(frame, cmd, float(speed)))
    out.close()


if __name__ == "__main__":
    main()
