"""Makes the simulator as unsteady as real life.

Drawn pictures are too good. On a real drive (see pilot/shadow.py) the lower
edge of the car ahead wandered up and down in the network's mask, and that is
the edge its distance is read from. The sizes below were measured on that drive,
by comparing the mask with the radar. The other flaw, a camera that nods with
the car, is in world.py.
"""
import numpy as np

from pilot.config import MOVABLE, ROAD


class Unsteady:
    """Wraps the network and spoils its masks. All sizes are rows of pixels."""

    BIAS = 1.0  # masks reach a little below the tyres
    DRIFT, DRIFT_LASTS = 1.2, 1.0  # wanders this far, over about this many seconds
    JITTER = 0.4  # different in every picture
    SLIP, SLIPS, SLIP_LASTS = 4.0, 0.4, 0.5  # now and then it is far off: size, times per second, seconds

    def __init__(self, eyes, seed=0, dt=0.05):
        self.eyes, self.size, self.dt = eyes, eyes.size, dt
        self.rng = np.random.default_rng(7000 + seed)
        self.drift = self.slip = self.slip_left = 0.0

    def __call__(self, frame):
        rng, keep = self.rng, np.exp(-self.dt / self.DRIFT_LASTS)
        self.drift = keep * self.drift + self.DRIFT * np.sqrt(1 - keep**2) * rng.normal()
        self.slip_left -= self.dt
        if self.slip_left <= 0:
            self.slip = 0.0
            if rng.random() < self.SLIPS * self.dt:
                self.slip, self.slip_left = self.SLIP * rng.normal(), rng.exponential(self.SLIP_LASTS)
        return move_lower_edge(self.eyes(frame), int(np.rint(self.BIAS + self.drift + self.slip + self.JITTER * rng.normal())))


def move_lower_edge(mask, rows):
    """Let everything movable reach `rows` further down, or less far if negative."""
    if rows == 0:
        return mask
    there, n = mask == MOVABLE, abs(rows)
    out = mask.copy()
    if rows > 0:
        for k in range(1, n + 1):
            out[k:][there[:-k] & (mask[k:] == ROAD)] = MOVABLE
    else:
        stays = np.zeros_like(there)
        stays[:-n] = there[n:]
        out[there & ~stays] = ROAD
    return out
