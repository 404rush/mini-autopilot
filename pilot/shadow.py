"""Compare the pilot with a human who drove the same road, on real footage.

    python -m pilot.shadow --out shadow.mp4

Downloads one minute of comma2k19 (50 MB, MIT licensed): video from behind the
windscreen, plus what the car itself logged. The pilot sees only the video, the
speed and how fast the car is turning. Its steering and braking are then
compared with the human's, and its distance to the car in front with the radar.
"""
import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from pilot.calibrate import calibrate
from pilot.config import Camera, Car, Config
from pilot.draw import Dashboard
from pilot.driver import Driver
from pilot.segment import Recorded, Segmenter
from pilot.video import VideoFile, frames_of

RAW = "https://raw.githubusercontent.com/commaai/comma2k19/master/"
DRIVE = "Example_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40/"
LOGS = [f"processed_log/{a}/{b}" for a in ("CAN/speed", "CAN/steering_angle", "CAN/radar", "IMU/gyro") for b in ("t", "value")]
FILES = ["video.hevc", "global_pose/frame_times", "global_pose/frame_velocities", "global_pose/frame_orientations", *LOGS]
# comma2k19 chunk 1 was recorded in a Toyota RAV4. Ratio and wheelbase are the
# values openpilot uses for it.
RAV4 = Car(wheelbase=2.65, steer_ratio=16.88)


def download(folder):
    for name in FILES:
        path = folder / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print("downloading", name)
            urllib.request.urlretrieve(RAW + urllib.parse.quote(DRIVE + name), path)


class Drive:
    """The logs, resampled to one row per video frame."""

    def __init__(self, folder):
        load = lambda name: np.load(folder / name, allow_pickle=False)
        self.t = load("global_pose/frame_times")
        on = lambda name, pick=lambda v: v: np.interp(self.t, load(f"processed_log/{name}/t"), pick(load(f"processed_log/{name}/value")))
        self.speed = on("CAN/speed", lambda v: v[:, 0])
        padded = np.pad(self.speed, 10, mode="edge")  # averaged over a second, to get rid of the jitter
        self.accel = np.gradient(np.convolve(padded, np.ones(21) / 21, "valid"), self.t)
        self.wheel = on("CAN/steering_angle")  # degrees at the steering wheel, left is positive
        smooth = lambda v: np.convolve(v[:, 2], np.ones(11) / 11, "same")
        self.yaw_rate = -on("IMU/gyro", smooth)  # the logger's third axis points down
        self.radar_t, self.radar = load("processed_log/CAN/radar/t"), load("processed_log/CAN/radar/value")
        self.velocity, self.orientation = load("global_pose/frame_velocities"), load("global_pose/frame_orientations")

    def radar_gap(self, i):
        """Nearest radar echo straight ahead, metres from the front bumper."""
        near = self.radar[np.abs(self.radar_t - self.t[i]) < 0.06]
        ahead = near[(near[:, 0] > 2) & (near[:, 0] < 100) & (np.abs(near[:, 1]) < 1.2)]
        return float(ahead[:, 0].min()) if len(ahead) else None

    def true_camera_aim(self):
        """Pitch and yaw of the camera against the direction of travel, from GPS
        and motion sensors. Used only to check calibrate.py."""
        # Each orientation is a quaternion: four numbers that stand for a turn
        # in 3D. This is the textbook way to write one as a rotation matrix.
        w, x, y, z = self.orientation.T
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        # The transposed matrix turns the velocity from map axes into camera axes.
        fwd, right, down = np.einsum("jin,nj->in", R, self.velocity)
        moving = self.speed > 5
        return float(np.arctan2(-down, fwd)[moving].mean()), float(np.arctan2(right, fwd)[moving].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/sample-drive"))
    ap.add_argument("--model", default="weights/road-seg-s.onnx")
    ap.add_argument("--out", type=Path, help="save an annotated video")
    ap.add_argument("--json", type=Path, help="save the numbers")
    args = ap.parse_args()
    video_out = VideoFile(args.out, 20) if args.out else None
    download(args.data)
    drive, eyes, video = Drive(args.data), Segmenter(args.model), args.data / "video.hevc"

    print("looking at every picture, about a minute on a laptop")
    masks = [eyes(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_of(video, limit=len(drive.t))]
    cam = calibrate(masks, Camera(), drive.speed[: len(masks)])
    if cam is None:
        raise SystemExit("not enough lane paint was found to calibrate")
    pitch, yaw = drive.true_camera_aim()

    cfg = Config(camera=cam, car=RAV4, set_speed=20.0, keep_left=False)
    driver, board = Driver(cfg, Recorded(masks)), Dashboard(cfg, title="comma2k19, one real minute")
    log = {k: [] for k in ("pilot_wheel", "human_wheel", "pilot_gap", "radar_gap", "line_seen", "takeover", "pilot_accel", "human_accel")}
    for i, frame in enumerate(frames_of(video, limit=len(masks))):
        speed, radar = float(drive.speed[i]), drive.radar_gap(i)
        cmd = driver.step(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), speed, float(drive.yaw_rate[i]))
        log["pilot_wheel"].append(np.degrees(cmd.steer) * RAV4.steer_ratio)
        log["human_wheel"].append(drive.wheel[i])
        log["pilot_gap"].append(cmd.lead.gap if cmd.lead else np.nan)
        log["radar_gap"].append(np.nan if radar is None else radar)
        log["line_seen"].append(cmd.lane.left or cmd.lane.right)
        log["takeover"].append(cmd.takeover)
        log["pilot_accel"].append(cmd.accel)
        log["human_accel"].append(drive.accel[i])
        if video_out:
            video_out.write(board.draw(frame, cmd, speed, human=drive.wheel[i]))
    if video_out:
        video_out.close()

    log = {k: np.array(v, float)[40:] for k, v in log.items()}  # the first two seconds are warm-up
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    apart = log["pilot_wheel"] - log["human_wheel"]
    worst = np.sort(apart**2)[-len(apart) // 10 :].sum() / (apart**2).sum()
    both = np.isfinite(log["pilot_gap"]) & np.isfinite(log["radar_gap"])
    radar, off = log["radar_gap"][both], 100 * (log["pilot_gap"] / log["radar_gap"] - 1)[both]
    out = {
        "camera_tilt_from_lanes_deg": [float(np.degrees(cam.pitch)), float(np.degrees(cam.yaw))],
        "camera_tilt_from_gps_deg": [float(np.degrees(pitch)), float(np.degrees(yaw))],
        "camera_height_m": cam.mount_height,
        "wheel_apart_deg": rms(apart),
        # How far apart a pilot would be that never touched the wheel.
        "wheel_apart_hands_off_deg": rms(log["human_wheel"]),
        "share_of_error_in_worst_tenth": float(worst),
        # The human on this drive hardly ever brakes harder than 2 m/s^2.
        "brakes_hard_share": float((log["pilot_accel"] < -2).mean()),
        "human_brakes_hard_share": float((log["human_accel"] < -2).mean()),
        "hardest_braking": float(-log["pilot_accel"].min()),
        "human_hardest_braking": float(-log["human_accel"].min()),
        "line_seen_share": float(log["line_seen"].mean()),
        "takeover_share": float(log["takeover"].mean()),
        "car_ahead_seen_share": float(both.sum() / np.isfinite(log["radar_gap"]).sum()),
        "gaps": [],
    }
    for lo, hi in ((20, 30), (30, 40), (40, 60), (60, 100)):
        m = (radar >= lo) & (radar < hi)
        if m.sum() > 20:
            out["gaps"].append({"from": lo, "to": hi, "pictures": int(m.sum()), "typical_error_percent": float(np.median(np.abs(off[m]))),
                                "bias_percent": float(np.median(off[m]))})

    print(f"camera tilt: {np.degrees(cam.pitch):.2f} degrees down, {np.degrees(cam.yaw):.2f} left. GPS says {np.degrees(pitch):.2f} and {np.degrees(yaw):.2f}")
    print(f"camera height, from the speed of the dashes: {cam.mount_height:.2f} m")
    print(f"steering wheel: {out['wheel_apart_deg']:.1f} degrees away from the human's. Never touching it would give {out['wheel_apart_hands_off_deg']:.1f}")
    print(f"braking harder than 2 m/s2: in {100 * out['brakes_hard_share']:.0f}% of the pictures, the human in {100 * out['human_brakes_hard_share']:.0f}%. "
          f"Hardest: {out['hardest_braking']:.1f} m/s2, the human {out['human_hardest_braking']:.1f}")
    print(f"lane lines seen in {100 * out['line_seen_share']:.0f}% of the pictures")
    print(f"car ahead seen in {100 * out['car_ahead_seen_share']:.0f}% of the pictures in which the radar saw one. Its distance, compared with the radar:")
    for g in out["gaps"]:
        way = "short" if g["bias_percent"] < 0 else "long"
        print(f"  {g['from']} to {g['to']} m: typically {g['typical_error_percent']:.0f}% off, more often too {way} ({g['pictures']} pictures)")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
