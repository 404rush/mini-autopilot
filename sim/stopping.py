"""How fast can it drive and still stop in time?

    python -m sim.stopping

Three cases on a straight road by day: a parked car, a parked autorickshaw, and
a car that we follow until it brakes as hard as it can. Every speed is tried on
six different roads.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2

from pilot.config import Camera, Config
from pilot.driver import Driver
from pilot.segment import Segmenter
from sim.drive import DT
from sim.flaws import Unsteady
from sim.render import Renderer
from sim.world import Road, Vehicle, World


def approach(case, kmh, seed, eyes, cheat=False, clean=False):
    """Returns (speed at impact in km/h, metres left when it stopped)."""
    speed = kmh / 3.6
    if case == "braking car":  # it starts at the gap the pilot likes to keep, and brakes after 8 s
        other = Vehicle(35 + 1.6 * speed, 0.0, speed, "car", (60, 60, 190), plan=[(0, speed), (8, 0.0)], brakes=8.0)
    else:
        other = Vehicle(210, 0.0, 0.0, case.split()[1], (60, 60, 190))
    world = World(Road(seed, straight=True), traffic=[other], speed=speed, seed=seed, shaky=not clean)
    cfg = Config(camera=Camera(pitch=0.03).resized(640, 480), set_speed=speed)
    if clean:  # this camera never dips, so there is nothing to correct
        cfg = replace(cfg, car=replace(cfg.car, dive=0.0))
    eye, driver = Renderer(cfg.camera, seed), Driver(cfg, eyes if clean else Unsteady(eyes, seed, DT))
    while world.speed > 0.3:
        frame, truth = eye.render(world, DT)
        if cheat:
            eyes.answer = truth
        cmd = driver.step(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), world.speed, world.yaw_rate, DT)
        world.step(cmd.steer, cmd.accel, DT)
        if world.crash():
            return 3.6 * world.speed, 0.0
    return 0.0, world.lead_gap()


def one_run(job):
    case, kmh, seed, model = job
    cv2.setNumThreads(1)
    return approach(case, kmh, seed, Segmenter(model, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=int, nargs="+", default=[50, 60, 70, 80, 90], help="km/h")
    ap.add_argument("--roads", type=int, default=6, help="how many roads per speed")
    ap.add_argument("--first-seed", type=int, default=20)
    ap.add_argument("--model", default="weights/road-seg-s.onnx")
    args = ap.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.roads)
    cases = [(case, kmh) for case in ("parked car", "parked auto", "braking car") for kmh in args.speeds]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = pool.map(one_run, [(*pair, seed, args.model) for pair in cases for seed in seeds])
        for case, kmh in cases:
            runs = [next(results) for _ in seeds]
            stops = [left for hit, left in runs if not hit]
            hits = [hit for hit, _ in runs if hit]
            line = f"{case:<12}{kmh:>4} km/h   stopped {len(stops)} of {len(runs)}"
            line += f", closest {min(stops):.1f} m" if stops else ""
            print(line + (f", hit it at up to {max(hits):.0f} km/h" if hits else ""), flush=True)


if __name__ == "__main__":
    main()
