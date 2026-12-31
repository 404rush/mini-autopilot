"""How far away is whoever is in front?

One camera cannot measure distance directly. But a car, a scooter or a person
stands on the road, so the lowest pixels of their shape are where the tyres or
feet touch the ground, and ground.py turns those pixels into metres. It works
without knowing what the thing is.
"""
from dataclasses import dataclass

import numpy as np

from pilot.config import MOVABLE
from pilot.ground import pixel_to_ground


@dataclass
class Lead:
    gap: float  # metres from our front bumper to its back
    speed: float  # its own speed, m/s
    unsure: float = 0.0  # how far off that speed may be, m/s


class LeadTracker:
    HALF_PATH = 0.95  # metres to each side of the lane middle that we need free
    NARROWEST = 0.25  # metres; thinner than this is noise, wider may be a person
    ACCEL = 10.0  # m/s^2; the thing in front may brake as hard as a car can
    NEWCOMER = 8.0  # m/s; something new may be this much faster or slower than we are
    ROWS_OFF = 1.3  # how far off one reading is, in rows of pixels

    def __init__(self, cam, nose=3.6):
        self.cam, self.nose = cam, nose
        self.per_row = cam.focal * cam.mount_height  # rows below the horizon = this / metres from the lens
        self.lens = nose - cam.forward  # from our bumper back to the lens
        self.x, self.P, self.age = None, None, 0.0  # the thing we follow
        self.rival, self.sightings = 0.0, 0  # another one that might replace it

    def look(self, mask, lane):
        """Distance to the nearest thing standing in our path, or None."""
        moving = mask == MOVABLE
        columns = np.nonzero(moving.any(0))[0]
        if len(columns) == 0:
            return None
        bottom = mask.shape[0] - moving[::-1, columns].argmax(0)  # lowest row in each column
        X, Y = pixel_to_ground(self.cam, columns + 0.5, bottom)
        in_path = np.isfinite(X) & (X < 90) & (np.abs(Y - lane.y(np.nan_to_num(X))) < self.HALF_PATH)
        columns, bottom = columns[in_path], bottom[in_path]

        nearest = None
        # Neighbouring columns belong to the same thing.
        for thing in np.split(np.arange(len(columns)), np.nonzero(np.diff(columns) > 2)[0] + 1):
            if len(thing) < 2:
                continue
            # Between the tyres we see a bumper, which hangs in the air and
            # would read too far. So use the lowest tenth of the columns.
            touch = np.percentile(bottom[thing], 90)
            x = float(pixel_to_ground(self.cam, columns[thing].mean(), touch)[0])
            wide = len(thing) * (x - self.cam.forward) / self.cam.focal
            if wide > self.NARROWEST and (nearest is None or x < nearest):
                nearest = x
        return None if nearest is None else nearest - self.nose

    def update(self, mask, lane, speed, dt):
        """Follow one thing over time with a small Kalman filter. Its state is
        the gap and how fast the gap changes.

        The filter compares rows of pixels, not metres. One row is half a metre
        of road at 15 m but 17 m at 80 m, so the same small mistake in the mask
        looks tiny in one place and huge in the other. In rows it is always the
        same size."""
        seen = self.look(mask, lane)
        if self.x is not None:
            F = np.array([[1, dt], [0, 1]])  # the gap changes by closing * dt
            push = self.ACCEL * np.array([dt**2 / 2, dt])  # and anybody may brake
            self.x, self.P = F @ self.x, F @ self.P @ F.T + np.outer(push, push)
            self.x[0] = max(self.x[0], -1.0)
            self.age += dt
        if seen is not None:
            row = self.per_row / (max(seen, -1.0) + self.lens)
            if self.x is not None:
                self._correct(row, speed)
            if self.x is None:
                metres = self.per_row / row
                unsure = metres**2 / self.per_row * self.ROWS_OFF
                self.x, self.P = np.array([metres - self.lens, 0.0]), np.diag([unsure**2, self.NEWCOMER**2])
                self.age, self.sightings = 0.0, 0
        if self.age > 0.8:
            self.x = None
        if self.x is None:
            return None
        return Lead(gap=max(float(self.x[0]), 0.0), speed=float(np.clip(speed + self.x[1], 0.0, 60.0)), unsure=float(np.sqrt(self.P[1, 1])))

    def _correct(self, row, speed):
        metres = self.x[0] + self.lens
        expected = self.per_row / metres
        H = np.array([-self.per_row / metres**2, 0.0])  # how the row moves when the gap grows by a metre
        miss, spread2 = row - expected, H @ self.P @ H + self.ROWS_OFF**2
        # The further off a reading is, the less it counts.
        noise2 = self.ROWS_OFF**2 * (1 + miss**2 / spread2 / 9)
        gain = self.P @ H / (H @ self.P @ H + noise2)
        self.x, self.P = self.x + gain * miss, self.P - np.outer(gain, H @ self.P)
        # Nothing in our lane drives towards us, so the gap cannot shrink
        # faster than we are driving.
        self.x[1] = np.clip(self.x[1], -speed, 15.0)

        if abs(miss) < 3 * np.sqrt(spread2):
            self.age, self.sightings = 0.0, 0
            return
        # Something somewhere else: a glitch, or somebody stepping out. If it
        # stays there, follow that one. Be quick about it when it is close.
        same = self.sightings > 0 and abs(row - self.rival) < 1.5 + 0.1 * row
        self.sightings, self.rival = self.sightings + 1 if same else 1, row
        if self.sightings >= (3 if miss > 6 else 12):
            self.x = None
