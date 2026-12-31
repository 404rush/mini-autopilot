"""The whole pilot in one call: picture in, steering and pedal out.

    driver = Driver(config, Segmenter("weights/road-seg-s.onnx"))
    command = driver.step(frame, speed)

The simulator and recorded video both go through this class, and only the
config differs. It expects the sizes of a real car. For a model car, multiply
every length and speed by the model's scale (see stage 7 in ROADMAP.md).
"""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from pilot import control
from pilot.lanes import Lane, LaneTracker
from pilot.lead import Lead, LeadTracker


@dataclass
class Command:
    steer: float  # road wheel angle, radians, left is positive
    accel: float  # m/s^2, negative is braking
    curvature: float
    lane: Lane
    lead: Optional[Lead]
    wanted_speed: float
    takeover: bool  # "please drive": the lane is too vague, or we are leaving it
    mask: np.ndarray
    tilt: float = 0.0  # how much further down the camera points than calibrated, from braking and hills


class Driver:
    def __init__(self, cfg, segmenter):
        self.cfg, self.see = cfg, segmenter
        self.cam = cfg.camera.resized(*segmenter.size)
        self.lanes = LaneTracker(self.cam, cfg.lane_width, keep_left=cfg.keep_left)
        self.leads = LeadTracker(self.cam, cfg.car.nose)
        self.curvature, self.lane = 0.0, None
        self.blurry = self.outside = 0.0  # seconds that something has been wrong
        self.last_speed, self.gaining = None, 0.0  # gaining: our own acceleration, m/s^2

    def step(self, frame, speed, yaw_rate=None, dt=0.05):
        """frame: RGB picture. speed: m/s. yaw_rate: rad/s if the car reports it."""
        cfg = self.cfg
        mask = self.see(frame)

        # Braking tips the nose down, and the camera with it. Without correction
        # the car ahead would seem to move away just when we brake for it.
        if self.last_speed is not None:
            self.gaining += ((speed - self.last_speed) / dt - self.gaining) * min(1.0, dt / 0.2)
        self.last_speed = speed
        dip = -cfg.car.dive * float(np.clip(self.gaining, -9, 4))
        self.lanes.cam = replace(self.cam, pitch=self.cam.pitch + dip)
        self.lanes.predict(speed * dt, None if yaw_rate is None else yaw_rate * dt)
        look = float(np.clip(speed * cfg.preview_time, 7.0, 32.0))
        lane = self.lanes.update(mask, look)
        self.leads.cam = replace(self.lanes.cam, pitch=self.lanes.cam.pitch + lane.tilt)  # hills
        lead = self.leads.update(mask, lane, speed, dt)

        # Ask for a human when the lane has been too vague for too long, or when
        # our own wheels seem to be over a line. Either way the pilot has failed.
        self.blurry = self.blurry + dt if lane.spread > 0.45 else 0.0
        self.outside = self.outside + dt if abs(lane.c) + cfg.car.width / 2 > lane.width / 2 else 0.0
        takeover = self.blurry > cfg.lost_after or self.outside > 0.2

        wanted = control.target_speed(lane, cfg)
        if takeover:
            wanted = min(wanted, 0.5 * speed)  # ease off while waiting
        now = self.curvature if yaw_rate is None or speed < 3 else yaw_rate / speed
        bend = control.steering_curvature(lane, speed, now, cfg)
        # The vaguer the lane, the less we chase its middle. What remains is the
        # last known bend of the road: straight on over a junction, and still
        # turning when the paint gives out halfway through a curve.
        trust = float(np.clip((0.9 - lane.spread) / 0.45, 0, 1))
        bend = trust * bend + (1 - trust) * lane.curve
        self.curvature = control.limit_curvature(bend, self.curvature, speed, cfg.limits, dt)
        self.lane = lane
        return Command(
            steer=control.wheel_angle(self.curvature, speed, cfg.car),
            accel=control.acceleration(speed, wanted, lead, cfg),
            curvature=self.curvature, lane=lane, lead=lead, wanted_speed=wanted, takeover=takeover, mask=mask,
            tilt=dip + lane.tilt,
        )


# ﹏𓊝﹏
