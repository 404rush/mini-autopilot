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


class LeadTracker:
    HALF_PATH = 0.95  # metres to each side of the lane middle that we need free
    NARROWEST = 0.25  # metres; thinner than this is noise, wider may be a person
    ACCEL = 8.0  # m/s^2; the thing in front may brake as hard as a car can
    NEWCOMER = 5.0  # m/s; most things that turn up ahead drive about as fast as we do, give or take this

    def __init__(self, cam, nose=3.6):
        self.cam, self.nose = cam, nose
        self.x, self.P, self.age = None, None, 0.0  # the thing we follow
        self.rival, self.sightings = None, 0  # another one that might replace it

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

    def noise(self, gap):
        """How far off a single reading may be, in metres. The mask is good to
        about half a row of pixels, and one row covers half a metre of road at
        15 m, 4 m at 40 m and 17 m at 80 m."""
        from_lens = gap + self.nose - self.cam.forward
        one_row = from_lens**2 / (self.cam.focal * self.cam.mount_height)
        return 0.3 + one_row / 2

    def update(self, mask, lane, speed, dt):
        """Follow one thing over time with a small Kalman filter. Its state is
        the gap and how fast the gap changes. Both start out vague and sharpen
        with every picture, sooner for near things than for far ones."""
        seen = self.look(mask, lane)
        if self.x is not None:
            F = np.array([[1, dt], [0, 1]])  # the gap changes by closing * dt
            push = self.ACCEL * np.array([dt**2 / 2, dt])  # and anybody may brake
            self.x, self.P = F @ self.x, F @ self.P @ F.T + np.outer(push, push)
            self.age += dt
        if seen is not None:
            noise = self.noise(seen)
            if self.x is not None and abs(seen - self.x[0]) < 2.5 * np.sqrt(self.P[0, 0] + noise**2):
                gain = self.P[:, 0] / (self.P[0, 0] + noise**2)
                self.x = self.x + gain * (seen - self.x[0])
                self.P = self.P - np.outer(gain, self.P[0])
                # Nothing in our lane drives towards us, so the gap cannot
                # shrink faster than we are driving.
                self.x[1] = np.clip(self.x[1], -speed, 15.0)
                self.age, self.rival = 0.0, None
            else:
                # Something somewhere else: a glitch, or somebody stepping out.
                # Three sightings in a row settle it.
                same = self.rival is not None and abs(seen - self.rival) < 2 + 0.15 * seen
                self.sightings = self.sightings + 1 if same else 1
                self.rival = seen
                if self.sightings >= 3:
                    self.x, self.P = np.array([seen, 0.0]), np.diag([noise**2, self.NEWCOMER**2])
                    self.age, self.rival = 0.0, None
        if self.age > 0.8:
            self.x = None
        if self.x is None:
            return None
        return Lead(gap=max(float(self.x[0]), 0.0), speed=float(np.clip(speed + self.x[1], 0.0, 60.0)))
