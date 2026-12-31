"""The simulated world: a road, a car that obeys simple physics, and traffic.

Nothing in here is drawn (see render.py) and nothing in here steers (see
pilot/). It only answers "where is everything now, and where will it be 50 ms
later".
"""
from dataclasses import dataclass, field

import numpy as np

from pilot.config import Car

STEP = 1.0  # metres between road samples
BUMP = 0.48  # degrees per second, the kick a bump gives to the nodding


@dataclass
class Line:
    """One painted line, d metres to the left of the middle of our lane."""

    d: float
    on: float = 3.0  # metres painted
    off: float = 0.0  # metres of gap, 0 = solid
    width: float = 0.12
    yellow: bool = False


class Road:
    """A road built from bends and straights, described by its curvature.

    `s` is distance along the road, `d` is distance to the left of the middle
    of our lane. India drives on the left, so by default our lane is the
    leftmost one and the other lanes are to the right.
    """

    def __init__(self, seed=0, length=3000, lane_width=3.5, lanes_left=0, lanes_right=1, tightest=90.0, dash=(3.0, 6.0),
                 left_hand_traffic=True, oncoming=True, straight=False, junctions=False):
        rng = np.random.default_rng(seed)
        self.lane_width, self.lanes_left, self.lanes_right = lane_width, lanes_left, lanes_right
        self.left_hand_traffic, self.oncoming = left_hand_traffic, oncoming
        n = int(length / STEP)
        k = np.zeros(n + 400)
        self.junctions = []  # [(start, end), ...], stretches without any lines
        at = 60  # start on a straight
        while at < n and not straight:
            ramp, hold = rng.integers(25, 50), rng.integers(20, 110)
            peak = rng.choice([-1, 1]) / np.exp(rng.uniform(np.log(tightest), np.log(700)))
            bend = np.concatenate([np.linspace(0, peak, ramp), np.full(hold, peak), np.linspace(peak, 0, ramp)])
            end = min(at + len(bend), len(k))
            k[at:end] = bend[: end - at]
            at = end + rng.integers(10, 90)
            if junctions:
                self.junctions.append((float(at), float(at + rng.integers(16, 27))))
                at = int(self.junctions[-1][1]) + rng.integers(10, 60)
        self.curvature = k
        self.heading = np.cumsum(k) * STEP
        self.x = np.cumsum(np.cos(self.heading)) * STEP
        self.y = np.cumsum(np.sin(self.heading)) * STEP
        self.length = n * STEP

        # Hills, as the angle by which they tip the picture. Measured on a real
        # drive: 0.37 degrees, changing over some 30 m.
        bumps = np.convolve(rng.normal(size=len(k) + 120), np.exp(-(np.arange(-60, 61) ** 2) / (2 * 15.0**2)), "valid")
        self.hills = np.radians(0.37) * bumps / bumps.std()

        w = lane_width
        self.left_edge, self.right_edge = w * (lanes_left + 0.5), -w * (lanes_right + 0.5)
        self.lines = [Line(self.left_edge - 0.15), Line(self.right_edge + 0.15)]
        for i in range(lanes_left + lanes_right):
            d = self.left_edge - w * (i + 1)
            centre = oncoming and i == (lanes_left + lanes_right - 1 if left_hand_traffic else 0) and lanes_left + lanes_right > 1
            self.lines.append(Line(d, 3.0, 0.0, 0.14, True) if centre else Line(d, *dash))
        self.shoulder = 0.6

    def at(self, s, d=0.0):
        """World position and heading of a point on the road."""
        i = np.asarray(s) / STEP
        grid = np.arange(len(self.x))
        x, y, h = (np.interp(i, grid, a) for a in (self.x, self.y, self.heading))
        return x - d * np.sin(h), y + d * np.cos(h), h

    def locate(self, x, y, near_s):
        """The inverse: how far along the road and how far left of centre."""
        i0 = max(int(near_s / STEP) - 15, 0)
        i1 = min(i0 + 45, len(self.x) - 1)
        i = i0 + int(np.argmin((self.x[i0:i1] - x) ** 2 + (self.y[i0:i1] - y) ** 2))
        h = self.heading[i]
        dx, dy = x - self.x[i], y - self.y[i]
        return i * STEP + dx * np.cos(h) + dy * np.sin(h), -dx * np.sin(h) + dy * np.cos(h)


@dataclass
class Vehicle:
    """Someone else on the road."""

    s: float
    d: float
    speed: float
    kind: str = "car"
    colour: tuple = (150, 150, 155)
    direction: int = 1  # -1 = coming towards us
    plan: list = field(default_factory=list)  # [(time, speed), ...]
    accel: float = 0.0
    brakes: float = 3.5  # m/s^2, how hard it slows down

    def move(self, t, dt):
        want = self.speed
        for when, speed in self.plan:
            if t >= when:
                want = speed
        change = np.clip(want - self.speed, -self.brakes * dt, 1.5 * dt)
        self.accel = change / dt
        self.speed += change
        self.s += self.direction * self.speed * dt


@dataclass
class Weather:
    daylight: float = 1.0  # 1 = noon, 0 = night
    rain: float = 0.0  # 0..1
    fog: float = 0.0  # 0..1
    paint: float = 1.0  # 1 = fresh lane paint, 0 = worn away
    tunnels: list = field(default_factory=list)  # [(start_s, end_s), ...]


class World:
    def __init__(self, road, weather=None, car=None, traffic=(), speed=12.0, seed=0, shaky=False):
        self.road, self.weather, self.car = road, weather or Weather(), car or Car()
        self.traffic, self.seed, self.t = list(traffic), seed, 0.0
        self.x, self.y, self.yaw = (float(a) for a in road.at(20.0))
        self.s, self.d = 20.0, 0.0
        self.speed, self.accel, self.steer, self.yaw_rate = speed, 0.0, 0.0, 0.0
        self.shaky, self.nod, self.nod_rate = shaky, 0.0, 0.0  # radians, positive = nose down
        self.bumps = np.random.default_rng(5000 + seed)
        self.dive = np.radians(self.bumps.uniform(0.15, 0.35))  # every car dips a little differently

    @property
    def heading_error(self):
        return (self.yaw - float(self.road.at(self.s)[2]) + np.pi) % (2 * np.pi) - np.pi

    @property
    def tip(self):
        """How far the picture is tipped right now, radians."""
        return self.nod + float(self.road.hills[int(self.s / STEP)]) if self.shaky else 0.0

    def step(self, steer, accel, dt=0.05):
        """Move everything forward by dt seconds.

        The car does not do what it is told instantly: the steering lags by
        about 0.15 s and turns at a limited rate, the engine and brakes lag by
        about 0.25 s, and tyre slip makes it turn less at speed.
        """
        car, n = self.car, 5
        h = dt / n
        for _ in range(n):
            rate = np.clip((np.clip(steer, -car.max_steer, car.max_steer) - self.steer) / 0.15, -0.6, 0.6)
            self.steer += rate * h
            self.accel += (np.clip(accel, -8.0, 2.5) - self.accel) * h / 0.25
            self.speed = max(0.0, self.speed + self.accel * h)
            curvature = np.tan(self.steer) / car.wheelbase / (1 + car.understeer * self.speed**2)
            self.yaw_rate = self.speed * curvature
            self.yaw += self.yaw_rate * h
            self.x += self.speed * np.cos(self.yaw) * h
            self.y += self.speed * np.sin(self.yaw) * h
        if self.shaky:
            self._bounce(dt)
        self.t += dt
        for v in self.traffic:
            v.move(self.t, dt)
        self.s, self.d = self.road.locate(self.x, self.y, self.s)

    def _bounce(self, dt):
        """The car nods on its springs: from bumps all the time, and nose down
        when it brakes. Both sizes were measured on a real drive, which nodded by
        0.08 degrees and dipped by about 0.27 degrees for every m/s^2 of braking."""
        w, damping = 2 * np.pi * 1.3, 0.3
        rest = -self.dive * self.accel
        bump = np.radians(BUMP) * min(1.0, self.speed / 10) * self.bumps.normal()
        self.nod_rate += (w**2 * (rest - self.nod) - 2 * damping * w * self.nod_rate) * dt + bump
        self.nod += self.nod_rate * dt

    def lead_gap(self):
        """True distance from our front bumper to the car in front, or None."""
        gaps = [v.s - SIZE[v.kind][0] / 2 - self.s - self.car.nose for v in self.traffic if v.direction > 0 and abs(v.d) < 1.2]
        gaps = [g for g in gaps if g > -4]
        return min(gaps) if gaps else None

    def crash(self):
        """What we are touching right now, oncoming traffic included, or None."""
        for v in self.traffic:
            length, width = SIZE[v.kind]
            lengthways = -self.car.tail < v.s - self.s + length / 2 and v.s - self.s - length / 2 < self.car.nose
            if lengthways and abs(v.d - self.d) < (width + self.car.width) / 2:
                return v.kind
        return None

    def over_line(self):
        """Is any part of our car outside our lane?"""
        return abs(self.d) + self.car.width / 2 > self.road.lane_width / 2


SIZE = {"car": (4.1, 1.72), "auto": (2.7, 1.32), "truck": (7.0, 2.35)}  # length, width
