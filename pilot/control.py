"""Turning a lane and a gap into steering and pedal.

Steering is pure pursuit: pick a point on the lane a second or two ahead and
drive the circle that passes through it. Speed is the Intelligent Driver
Model, a formula from traffic research that keeps a time gap and eases to a
stop. Both fit in a few lines, and you can work out by hand what they will do.
"""
import numpy as np


def steering_curvature(lane, speed, now, cfg, delay=0.2):
    """The curvature (1 / radius) that brings the car back to the lane middle.

    A command takes about `delay` seconds to act. Until then the car keeps
    driving the bend it is already in, `now`, so aim from where that leaves it.
    """
    look = float(np.clip(speed * cfg.preview_time, 7.0, 32.0))
    s = speed * delay
    # The aim point, seen from the car's position and heading after s metres.
    y = float(lane.y(s + look)) - now * s**2 / 2 - now * s * look
    return 2 * y / (look**2 + y**2)


def wheel_angle(curvature, speed, car):
    """Road wheel angle that produces a curvature. Tyres slip more at speed,
    so the same bend needs a little more steering."""
    return float(np.clip(np.arctan(curvature * car.wheelbase * (1 + car.understeer * speed**2)), -car.max_steer, car.max_steer))


def limit_curvature(want, last, speed, limits, dt):
    """Never swerve, whatever the controller asks for."""
    v2 = max(speed, 2.0) ** 2
    step = limits.lateral_jerk / v2 * dt
    want = np.clip(want, last - step, last + step)
    return float(np.clip(want, -limits.lateral_accel / v2, limits.lateral_accel / v2))


def target_speed(lane, cfg):
    """Slow down for bends."""
    return float(min(cfg.set_speed, np.sqrt(cfg.comfort_lateral_accel / max(abs(lane.curve), 1e-4))))


def acceleration(speed, wanted, lead, cfg):
    """Intelligent Driver Model (Treiber, Hennecke and Helbing, 2000), with one
    addition: hard braking needs a reason. The formula also brakes hard when a
    gap is merely short, and one wrong reading is enough to make it look short.
    So the limit only rises when the gap also seems to be closing fast."""
    a, b = cfg.limits.accel, 2.0
    hardest = cfg.limits.brake
    if speed > wanted:
        pull = -0.6 * (speed - wanted)
    else:
        pull = a * (1 - (speed / max(wanted, 0.1)) ** 4)
    if lead is not None:
        closing = speed - lead.speed
        safe = cfg.standstill_gap + max(0.0, speed * cfg.time_gap + speed * closing / (2 * np.sqrt(a * b)))
        pull = min(pull, a * (1 - (safe / max(lead.gap, 0.5)) ** 2))
        # The braking it takes to stop closing in with 2 m to spare. How unsure
        # we are is taken off the closing speed first, which stops most false
        # alarms but not all.
        needed = max(closing - lead.unsure, 0.0) ** 2 / (2 * max(lead.gap - 2.0, 0.5))
        if needed > cfg.limits.emergency_from:
            hardest = cfg.limits.emergency_brake
        elif needed > cfg.limits.firm_from:
            hardest = cfg.limits.firm_brake
    return float(np.clip(pull, -hardest, a))
