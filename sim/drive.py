"""Let the pilot drive the simulated car, and keep score.

    python -m sim.drive                         # one minute, daylight
    python -m sim.drive --scene night rain      # pick conditions
    python -m sim.drive --all --seeds 3         # every scene, as a table
    python -m sim.drive --video out.mp4         # save what it saw
    python -m sim.drive --show                  # watch live (needs a screen)

The camera nods, the road has hills and the network's masks are unsteady, all as
much as on a real drive (see flaws.py). --clean switches that off.

The loop is closed: the steering that comes out changes where the car is, and
so changes the next picture. A mask that looks fine on one photo can still put
the car in a ditch here, because small errors add up.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from pilot.config import Camera, Config, fit
from pilot.driver import Driver
from sim.flaws import Unsteady
from sim.render import Renderer
from sim.world import Road, Vehicle, Weather, World

DT = 0.05  # the camera runs at 20 pictures a second


@dataclass
class Scene:
    weather: Weather = field(default_factory=Weather)
    road: dict = field(default_factory=dict)
    stop_and_go: bool = False
    note: str = ""


SCENES = {
    "day": Scene(note="clear, fresh paint"),
    "traffic": Scene(stop_and_go=True, note="the car in front brakes to a stop and sets off again"),
    "rain": Scene(Weather(rain=0.8, daylight=0.85), note="heavy rain, wet road, drops on the glass"),
    "night": Scene(Weather(daylight=0.0), note="headlights only"),
    "night-rain": Scene(Weather(daylight=0.03, rain=0.7), note="both at once"),
    "fog": Scene(Weather(fog=0.8), note="about 60 m of visibility"),
    "tunnel": Scene(Weather(tunnels=[(130, 330), (480, 640)]), dict(oncoming=False), note="sudden dark, then glare"),
    "worn-paint": Scene(Weather(paint=0.35), note="lane lines mostly rubbed away"),
    "no-paint": Scene(Weather(paint=0.0), dict(lanes_right=0), note="a single lane with no markings at all"),
    "junctions": Scene(road=dict(junctions=True), note="side roads, where all lines stop for about 20 m"),
}
COLOURS = [(152, 152, 158), (58, 58, 188), (212, 214, 216), (138, 92, 44), (46, 44, 42), (120, 150, 170)]


def build(scene, seed=0, speed=12.0, shaky=False):
    """A repeatable world: the same seed always gives the same road and traffic."""
    rng = np.random.default_rng(1000 + seed)
    road = Road(seed, **scene.road)
    pick = lambda: COLOURS[rng.integers(len(COLOURS))]
    kind = lambda: str(rng.choice(["car", "car", "auto", "truck"]))
    cruise = float(rng.uniform(9.5, 12.5))
    plan = [(0, cruise)]
    if scene.stop_and_go:
        plan += [(12, 5.0), (18, cruise), (28, 0.0), (36, cruise), (48, 3.0), (54, cruise)]
    traffic = [Vehicle(20 + rng.uniform(35, 55), 0.0, cruise, kind() if not scene.stop_and_go else "car", pick(), 1, plan)]
    for lane in range(1, road.lanes_right + 1):
        for s in np.cumsum(rng.uniform(25, 90, 14)):
            if road.oncoming:
                traffic.append(Vehicle(60 + s * 2.2, -lane * road.lane_width, rng.uniform(9, 14), kind(), pick(), -1))
            else:
                traffic.append(Vehicle(20 + s, -lane * road.lane_width, rng.uniform(10, 14), kind(), pick(), 1))
    return World(road, replace(scene.weather), traffic=traffic, speed=speed, seed=seed, shaky=shaky)


def run(scene, segmenter, cfg=None, seed=0, seconds=60.0, on_frame=None, cheat=False, clean=False):
    """Drive one scene. Returns the scorecard.

    The lane counts as kept only if the whole car, not just its middle, stayed
    between the lines until the end.

    cheat=True hands the pilot the renderer's perfect mask, which separates
    mistakes in seeing from mistakes in driving. clean=True leaves out the
    nodding camera and the unsteady masks."""
    cfg = cfg or Config(camera=Camera(pitch=0.03).resized(640, 480), set_speed=14.0)
    if clean:  # this camera never dips, so there is nothing to correct
        cfg = replace(cfg, car=replace(cfg.car, dive=0.0))
    world = build(scene, seed, shaky=not clean)
    if world.road.lanes_right == 0:
        world.road.lines = []
    # The pilot's idea of its camera is slightly wrong, as it always is in life.
    rng = np.random.default_rng(seed)
    real = replace(cfg.camera, pitch=cfg.camera.pitch + rng.normal(0, 0.003), yaw=cfg.camera.yaw + rng.normal(0, 0.004))
    eye = Renderer(real, seed)
    driver = Driver(cfg, segmenter if clean else Unsteady(segmenter, seed, DT))
    log = {k: [] for k in ("offset", "over_line", "speed", "gap", "gap_seen", "takeover", "steer", "accel", "spread")}
    ended = "finished"
    for i in range(int(seconds / DT)):
        frame, truth = eye.render(world, DT)
        if cheat:
            segmenter.answer = truth
        cmd = driver.step(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), world.speed, world.yaw_rate, DT)
        gap = world.lead_gap()
        for key, value in (("offset", world.d), ("over_line", world.over_line()), ("speed", world.speed), ("gap", gap), ("takeover", cmd.takeover),
                           ("gap_seen", cmd.lead.gap if cmd.lead else None), ("steer", cmd.steer), ("accel", cmd.accel), ("spread", cmd.lane.spread)):
            log[key].append(value)
        if on_frame is not None and on_frame(frame, truth, cmd, world) is False:
            ended = "stopped"
            break
        world.step(cmd.steer, cmd.accel, DT)
        if world.crash():
            ended = f"hit a {world.crash()}"
            break
        if abs(world.d) > world.road.lane_width / 2 + 0.4:
            ended = "left the lane"
            break
    d = np.array(log["offset"])
    gaps = [g for g in log["gap"] if g is not None]
    over = float(np.sum(log["over_line"]) * DT)
    return {"ended": ended, "kept_lane": ended in ("finished", "stopped") and over == 0, "seconds_over_line": over, "seconds": len(d) * DT, "rms_offset": float(np.sqrt((d**2).mean())), "max_offset": float(np.abs(d).max()),
            "metres": float(np.sum(log["speed"]) * DT), "takeover": float(np.mean(log["takeover"])), "brakes_hard": float(np.mean(np.array(log["accel"]) < -3)), "min_gap": min(gaps) if gaps else None, "log": log}


class PerfectEyes:
    """Stands in for the network when cheat=True."""

    size, answer = (384, 288), None

    def __call__(self, frame):
        return fit(self.answer, self.size, labels=True)


def eyes_for(args, threads=0):
    if args.cheat:
        return PerfectEyes()
    from pilot.segment import Segmenter

    return Segmenter(args.model, threads)


def one_run(job):
    """One scene and one seed, in a process of its own."""
    name, seed, args = job
    cv2.setNumThreads(1)
    return run(SCENES[name], eyes_for(args, 1), seed=seed, seconds=args.seconds, cheat=args.cheat, clean=args.clean)


def run_on_screen(name, seed, args, eyes, video):
    """The same, drawn frame by frame."""
    from pilot.draw import Dashboard

    board = Dashboard(Config(camera=Camera(pitch=0.03).resized(640, 480)), title=f"simulator: {name}")

    def show(frame, truth, cmd, world):
        picture = board.draw(frame, cmd, world.speed)
        if video:
            video.write(picture)
        if args.show:
            cv2.imshow("mini-autopilot", picture)
            return cv2.waitKey(1) != ord("q")

    return run(SCENES[name], eyes, seed=seed, seconds=args.seconds, on_frame=show, cheat=args.cheat, clean=args.clean)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", nargs="+", default=["day"], choices=list(SCENES), help="one or more scenes")
    ap.add_argument("--all", action="store_true", help="run every scene")
    ap.add_argument("--seeds", type=int, default=1, help="how many different roads per scene")
    ap.add_argument("--first-seed", type=int, default=0, help="start from this road, to test on ones nobody has looked at")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--model", default="weights/road-seg-s.onnx")
    ap.add_argument("--cheat", action="store_true", help="use perfect masks instead of the network")
    ap.add_argument("--clean", action="store_true", help="a perfectly still camera and steady masks")
    ap.add_argument("--video", type=Path, help="save an annotated video")
    ap.add_argument("--show", action="store_true", help="open a window (q quits)")
    ap.add_argument("--json", type=Path, help="save the scores")
    args = ap.parse_args()

    names = list(SCENES) if args.all else args.scene
    jobs = [(name, seed, args) for name in names for seed in range(args.first_seed, args.first_seed + args.seeds)]
    if args.show or args.video:
        from pilot.video import VideoFile

        eyes, video = eyes_for(args), VideoFile(args.video, 1 / DT) if args.video else None
        scores = (run_on_screen(name, seed, args, eyes, video) for name, seed, _ in jobs)
        pool = None
    else:
        pool = ProcessPoolExecutor(min(os.cpu_count() or 1, len(jobs)))
        scores = pool.map(one_run, jobs)

    results = {}
    print(f"{'scene':<12}{'kept lane':>10}{'metres':>9}{'typical offset':>16}{'worst':>8}{'asked for help':>16}{'braked hard':>13}{'closest gap':>13}")
    for name in names:
        rows = [next(scores) for _ in range(args.seeds)]
        good = sum(r["kept_lane"] for r in rows)
        gaps = [r["min_gap"] for r in rows if r["min_gap"] is not None]
        print(f"{name:<12}{f'{good}/{len(rows)}':>10}{sum(r['metres'] for r in rows):>9.0f}{np.sqrt(np.mean([r['rms_offset'] ** 2 for r in rows])):>14.2f} m"
              f"{max(r['max_offset'] for r in rows):>6.2f} m{100 * np.mean([r['takeover'] for r in rows]):>14.0f} %{100 * np.mean([r['brakes_hard'] for r in rows]):>11.1f} %{(f'{min(gaps):.1f} m' if gaps else '-'):>13}", flush=True)
        for r in rows:
            if r["ended"] not in ("finished", "stopped"):
                print(f"{'':<12}  {r['ended']} after {r['seconds']:.0f} s")
            elif not r["kept_lane"]:
                print(f"{'':<12}  part of the car was over a line for {r['seconds_over_line']:.1f} s")
        results[name] = [{k: v for k, v in r.items() if k != "log"} for r in rows]
    if pool:
        pool.shutdown()
    elif video:
        video.close()
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
