"""The pilot with perfect masks, so a failure here is a driving bug."""
import cv2
import numpy as np
import pytest

from pilot import control
from pilot.calibrate import calibrate
from pilot.config import LANE, ROAD, UNDRIVABLE, Camera, Config, fit
from pilot.driver import Driver
from pilot.ground import ground_to_pixel
from pilot.lanes import Lane, LaneTracker
from pilot.lead import Lead
from sim.drive import SCENES, PerfectEyes, build, run
from sim.render import Renderer
from sim.stopping import approach
from sim.world import Road, Weather, World

CFG = Config()
lane = lambda c=0.0, slope=0.0, curve=0.0: Lane(c, slope, curve, 3.5, 0.1, 15.0, True, True)


def test_steers_towards_the_lane():
    assert control.steering_curvature(lane(c=0.5), 12, 0.0, CFG) > 0  # lane is to the left, turn left
    assert control.steering_curvature(lane(c=-0.5), 12, 0.0, CFG) < 0
    # Centred in a bend and already turning with it: change nothing.
    assert abs(control.steering_curvature(lane(curve=0.01), 12, 0.01, CFG) - 0.01) < 0.0005


def test_never_swerves():
    k = 0.0
    for _ in range(200):
        k = control.limit_curvature(1.0, k, 20.0, CFG.limits, 0.05)
    assert k * 20**2 <= CFG.limits.lateral_accel + 1e-6


def test_brakes_for_a_stopped_car():
    assert control.acceleration(14, 14, Lead(gap=18, speed=0), CFG) < -3
    assert control.acceleration(14, 14, Lead(gap=120, speed=14), CFG) > -0.5
    assert control.acceleration(0, 14, None, CFG) > 1


def test_settles_behind_a_slower_car():
    speed, gap = 14.0, 60.0
    for _ in range(1200):  # one minute
        speed += control.acceleration(speed, 14, Lead(gap=gap, speed=9.0), CFG) * 0.05
        gap += (9.0 - speed) * 0.05
    assert abs(speed - 9) < 0.1
    assert 9 * CFG.time_gap < gap < 9 * CFG.time_gap + 3 * CFG.standstill_gap


@pytest.mark.parametrize("offset,turn", [(0.0, 0.0), (0.6, 0.03), (-0.7, -0.04)])
def test_measures_where_the_car_is(offset, turn):
    road = Road(5, straight=True)
    world = World(road)
    world.x, world.y, h = (float(a) for a in road.at(100.0, offset))
    world.s, world.yaw = 100.0, h + turn
    cam = Camera(pitch=0.03).resized(640, 480)
    _, mask = Renderer(cam, 3).render(world)
    tracker = LaneTracker(cam.resized(384, 288))
    small = cv2.resize(mask, (384, 288), interpolation=cv2.INTER_NEAREST)
    for _ in range(4):
        found = tracker.update(small)
    assert abs(found.c + offset) < 0.12  # the car is `offset` left of centre, so the centre is that far right
    assert abs(found.slope + turn) < 0.012
    assert abs(found.width - 3.5) < 0.25


def test_wide_video_gives_the_same_metres():
    """Phones record 16:9 and the network is 4:3."""
    road = Road(5, straight=True)
    world = World(road)
    world.x, world.y, world.yaw = (float(a) for a in road.at(100.0, 0.5))
    world.s = 100.0
    wide = Camera(1280, 720, focal=950.0, pitch=0.03)
    _, mask = Renderer(wide, 3).render(world)
    small = fit(mask, (384, 288), labels=True)
    tracker = LaneTracker(wide.resized(384, 288))
    for _ in range(4):
        found = tracker.update(small)
    assert abs(found.c + 0.5) < 0.12 and abs(found.width - 3.5) < 0.25


def test_finds_how_the_camera_is_mounted():
    """Give it a wrong height and no tilt. It should work both out."""
    truth = Camera(pitch=0.055, yaw=0.02, mount_height=1.45).resized(640, 480)
    road, eye = Road(9, dash=(3, 6), straight=True), Renderer(truth, 4)
    world, masks, speed = World(road), [], 15.0
    for i in range(160):
        world.s = 40 + i * speed * 0.05
        world.x, world.y, world.yaw = (float(a) for a in road.at(world.s, 0.2))
        masks.append(cv2.resize(eye.render(world)[1], (384, 288), interpolation=cv2.INTER_NEAREST))
    found = calibrate(masks, Camera().resized(640, 480), np.full(len(masks), speed))
    assert abs(found.pitch - truth.pitch) < np.radians(0.35)
    assert abs(found.yaw - truth.yaw) < np.radians(0.35)
    assert abs(found.mount_height - truth.mount_height) < 0.08


@pytest.mark.parametrize("name", ["day", "no-paint"])
def test_stays_in_lane(name):
    score = run(SCENES[name], PerfectEyes(), seed=3, seconds=15, cheat=True)
    assert score["ended"] == "finished" and score["max_offset"] < 0.6


@pytest.mark.parametrize("case", ["parked car", "braking car"])
def test_stops_in_time(case):
    hit, left = approach(case, 50, 3, PerfectEyes(), cheat=True)
    assert not hit and 1 < left < 8


@pytest.mark.parametrize("hill", [-0.6, 0.6])
def test_notices_a_hill(hill):
    """A tipped picture makes the lane seem to change its width."""
    cam = Camera(pitch=0.03).resized(640, 480)
    world = World(Road(5, straight=True), shaky=True)
    world.road.hills[:] = np.radians(hill)
    world.x, world.y, world.yaw = (float(a) for a in world.road.at(100.0))
    world.s = 100.0
    _, mask = Renderer(cam, 3).render(world)
    small = cv2.resize(mask, (384, 288), interpolation=cv2.INTER_NEAREST)
    tracker = LaneTracker(cam.resized(384, 288))
    for _ in range(10):
        tracker.predict(0.6, 0.0)
        found = tracker.update(small)
    assert abs(np.degrees(found.tilt) - hill) < 0.15


def flat_road(lines, left_edge, right_edge):
    """A mask of a straight, flat road. All positions are metres left of the car."""
    cam, X = Camera(pitch=0.03).resized(384, 288), np.linspace(4, 60, 150)
    mask = np.full((288, 384), UNDRIVABLE, np.uint8)
    strips = [(left_edge, right_edge, ROAD)] + [(d + 0.06, d - 0.06, LANE) for d in lines]
    for a, b, what in strips:
        a, b = (np.stack(ground_to_pixel(cam, X, np.full_like(X, side)), 1) for side in (a, b))
        cv2.fillPoly(mask, [np.int32(np.concatenate([a, b[::-1]]) * 16)], what, cv2.LINE_8, 4)
    return cam, mask


@pytest.mark.parametrize("lines,edges", [((1.75,), (2.35, -12)), ((2.5, -2.5), (3.1, -3.1))])
def test_no_hill_without_evidence(lines, edges):
    """A single line, or a very wide lane, says nothing about hills."""
    cam, mask = flat_road(lines, *edges)
    tracker = LaneTracker(cam)
    for _ in range(100):
        tracker.predict(0.6, 0.0)
        found = tracker.update(mask)
    assert abs(np.degrees(found.tilt)) < 0.15


def test_brakes_hard_only_for_a_reason():
    # Short gap, same speed: open it up, but don't slam the brakes.
    assert -CFG.limits.brake <= control.acceleration(17, 17, Lead(gap=12, speed=17), CFG) < -1
    # The same gap to something that stands still is an emergency.
    assert control.acceleration(17, 17, Lead(gap=12, speed=0), CFG) == -CFG.limits.emergency_brake


@pytest.mark.parametrize("name", ["junctions", "traffic"])
def test_copes_with_a_rough_ride(name):
    score = run(SCENES[name], PerfectEyes(), seed=3, seconds=30, cheat=True)
    assert score["kept_lane"]


def test_reads_the_right_gap_while_braking():
    """The dip of the car's nose must not leak into the clean simulator."""
    log = run(SCENES["traffic"], PerfectEyes(), seed=1, seconds=32, cheat=True, clean=True)["log"]
    off = [seen / gap - 1 for seen, gap, accel in zip(log["gap_seen"], log["gap"], log["accel"]) if seen and gap and gap < 40 and accel < -1.5]
    assert len(off) > 10 and np.abs(np.median(off)) < 0.12


def test_asks_for_help_when_it_sees_nothing():
    class Blind:
        size = (384, 288)

        def __call__(self, frame):
            return np.full((288, 384), UNDRIVABLE, np.uint8)

    driver = Driver(CFG, Blind())
    asked = [driver.step(None, 12.0).takeover for _ in range(60)]
    assert not asked[0] and asked[-1]


def test_same_seed_same_world():
    a, b = build(SCENES["traffic"], 4), build(SCENES["traffic"], 4)
    assert np.array_equal(a.road.curvature, b.road.curvature)
    assert [v.s for v in a.traffic] == [v.s for v in b.traffic]
