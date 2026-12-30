"""Make labelled training pictures with the simulator.

    python -m train.make_sim_data --out data/sim --count 2400

Every picture gets its own mix of road, camera position, weather and traffic.
The seeds start far above the ones sim.drive uses, so the network is never
tested on a road it was trained on.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from pilot.config import Camera
from sim.render import Renderer
from sim.world import Road, Vehicle, Weather, World

FIRST_SEED = 100_000
PER_WORLD = 12


def random_weather(rng, tunnel):
    w = Weather(daylight=float(rng.uniform(0.55, 1.0)), paint=float(rng.uniform(0.6, 1.0)))
    kind = rng.random()
    if kind < 0.30:
        w.daylight = float(rng.uniform(0.0, 0.25))
    if rng.random() < 0.30:
        w.rain = float(rng.uniform(0.2, 1.0))
    if rng.random() < 0.15:
        w.fog = float(rng.uniform(0.2, 0.9))
    if rng.random() < 0.25:
        w.paint = float(rng.uniform(0.0, 0.5))
    if tunnel:
        w.tunnels = [(300, 700), (1100, 1500), (1900, 2300)]
    return w


def one_world(job):
    index, out, width, height = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(FIRST_SEED + index)
    lanes_left, lanes_right = int(rng.integers(0, 2)), int(rng.integers(0, 3))
    dash = [(3.0, 6.0), (3.0, 9.0), (1.5, 3.0), (3.0, 4.5), (6.0, 3.0)][rng.integers(5)]
    road = Road(FIRST_SEED + index, 2600, float(rng.uniform(3.0, 3.8)), lanes_left, lanes_right, 60.0, dash,
                left_hand_traffic=bool(rng.random() < 0.6), oncoming=bool(rng.random() < 0.6))
    if lanes_left + lanes_right == 0 and rng.random() < 0.5:
        road.lines = []  # a village road without any markings
    cam = Camera(focal=910 * float(np.exp(rng.normal(-0.05, 0.15))), mount_height=float(rng.uniform(1.1, 1.6)),
                 pitch=float(rng.normal(0.025, 0.02)), yaw=float(rng.normal(0, 0.02))).resized(width, height)
    eye = Renderer(cam, FIRST_SEED + index, hood=float(rng.choice([0, rng.uniform(0.02, 0.2)])))
    tunnel = rng.random() < 0.2
    colours = lambda: tuple(float(c) for c in np.clip(rng.uniform(30, 225) + rng.normal(0, 30, 3), 15, 240))
    for j in range(PER_WORLD):
        s = float(rng.uniform(40, 2300))
        traffic = []
        for lane in range(-lanes_left, lanes_right + 1):
            at = s + rng.uniform(6, 60)
            while at < s + 130 and rng.random() < 0.7:
                against = road.oncoming and lane != 0 and (lane > 0) == road.left_hand_traffic
                traffic.append(Vehicle(at, -lane * road.lane_width + rng.normal(0, 0.25), 10, str(rng.choice(["car", "car", "car", "auto", "truck"])),
                                       colours(), -1 if against else 1, accel=float(rng.choice([0, -1]))))
                at += rng.uniform(9, 60)
        world = World(road, random_weather(rng, tunnel), traffic=traffic)
        d, turn = float(rng.normal(0, 0.55)), float(rng.normal(0, 0.035))
        world.x, world.y, heading = (float(a) for a in road.at(s, d))
        world.s, world.d, world.yaw, world.t = s, d, heading + turn, float(rng.uniform(0, 50))
        eye.exposure = float(np.exp(rng.normal(0, 0.22)))
        frame, mask = eye.render(world, dt=0.0)
        name = f"{index:05d}_{j:02d}_{index % 10}"  # the last digit keeps whole roads out of training
        cv2.imwrite(str(out / "img" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 96))])
        cv2.imwrite(str(out / "mask" / f"{name}.png"), mask)
    return PER_WORLD


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/sim"))
    ap.add_argument("--count", type=int, default=2400)
    ap.add_argument("--size", type=int, nargs=2, default=(582, 437), metavar=("W", "H"))
    args = ap.parse_args()
    for sub in ("img", "mask"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    jobs = [(i, args.out, *args.size) for i in range(int(np.ceil(args.count / PER_WORLD)))]
    made = 0
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for n in pool.map(one_world, jobs):
            made += n
            if made % 600 < PER_WORLD:
                print(f"{made} pictures", flush=True)


if __name__ == "__main__":
    main()
