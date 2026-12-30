"""Can the pilot tell how a camera is tilted, on drives it has never seen?

    python -m pilot.tilt_test

Downloads the five labelled drives of comma.ai's calibration challenge (190 MB,
day, dusk and night) and compares the tilt worked out from lane lines with the
answer that comes with them. The videos have no licence attached, so they stay
on this machine and are not part of the repository.
"""
import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from pilot.calibrate import calibrate
from pilot.config import Camera, Config
from pilot.driver import Driver
from pilot.segment import Recorded, Segmenter
from pilot.video import frames_of

RAW = "https://raw.githubusercontent.com/commaai/calib_challenge/main/labeled/"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/calib-challenge"))
    ap.add_argument("--model", default="weights/road-seg-s.onnx")
    args = ap.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    eyes, misses = Segmenter(args.model), []
    print(f"{'drive':<7}{'down, answer':>13}{'pilot':>8}{'left, answer':>15}{'pilot':>8}{'lane lines found':>19}")
    for i in range(5):
        for name in (f"{i}.txt", f"{i}.hevc"):
            if not (args.data / name).exists():
                urllib.request.urlretrieve(RAW + name, args.data / name)
        answer = np.degrees(np.nanmean(np.loadtxt(args.data / f"{i}.txt"), 0))
        masks = [eyes(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_of(args.data / f"{i}.hevc")]
        cam = calibrate(masks, Camera())
        if cam is None:
            print(f"{i:<7}not enough lane paint")
            continue
        # There is no speed log for these, so the tracker gets a rough guess.
        driver = Driver(Config(camera=cam), Recorded(masks))
        lanes = [driver.step(None, 20.0).lane for _ in masks]
        found = np.mean([lane.left or lane.right for lane in lanes])
        ours = np.degrees([cam.pitch, cam.yaw])
        misses.append(np.abs(ours - answer))
        print(f"{i:<7}{answer[0]:>12.2f}°{ours[0]:>7.2f}°{answer[1]:>14.2f}°{ours[1]:>7.2f}°{100 * found:>17.0f} %", flush=True)
    down, left = np.mean(misses, 0)
    print(f"average miss: {down:.2f}° down, {left:.2f}° left")


if __name__ == "__main__":
    main()
