"""From a mask to "the lane bends left, and we sit 20 cm right of its middle".

The lane is described by four numbers, measured in the car's own axes:

    c      metres from the car to the middle of the lane (left is positive)
    slope  heading of the lane relative to the car, radians
    curve  how hard it bends, 1 / radius
    width  metres between the two lines

so the middle of the lane is  y(X) = c + slope * X + curve * X^2 / 2.

A Kalman filter carries these from frame to frame. Between frames it moves the
old lane by however far the car drove. Then it corrects that guess with the
paint it can see. When paint disappears for a moment (a gap between dashes, a
wiper, a truck) the guess carries on by itself and its uncertainty grows. That
uncertainty is what tells the rest of the program when to stop trusting it.
"""
from dataclasses import dataclass

import numpy as np

from pilot.config import LANE, MOVABLE, MY_CAR, ROAD
from pilot.ground import ground_to_pixel, pixel_to_ground

FAR = 45.0  # metres; past this a pixel covers too much road to be useful


@dataclass
class Lane:
    c: float
    slope: float
    curve: float
    width: float
    spread: float  # uncertainty of the middle of the lane at `look`, metres
    look: float
    left: bool  # is the line on this side visible right now?
    right: bool
    by_edge: bool = False  # no paint, so following the edge of the road

    def y(self, X, offset=0.0):
        X = np.asarray(X, float)
        return self.c + self.slope * X + self.curve * X**2 / 2 + offset


def runs(row_mask):
    """Every horizontal run of True pixels: (row, first column, last column + 1)."""
    padded = np.zeros((row_mask.shape[0], row_mask.shape[1] + 2), np.int8)
    padded[:, 1:-1] = row_mask
    change = np.diff(padded, axis=1)
    rows, start = np.nonzero(change == 1)
    return rows, start, np.nonzero(change == -1)[1]


def paint_points(mask, cam):
    """Lane paint as points on the road: X, Y, and how far to trust each one.

    Each image row gives one point per line, at the middle of the paint. Wide
    runs are stop lines, zebra crossings or mistakes, and are thrown away.
    """
    rows, a, b = runs(mask == LANE)
    X, Y = pixel_to_ground(cam, (a + b) / 2, rows + 0.5)
    metres_per_pixel = (X - cam.forward) / cam.focal
    ok = np.isfinite(X) & (X < FAR) & ((b - a) * metres_per_pixel < 0.45 + 2 * metres_per_pixel)
    X, Y, m = X[ok], Y[ok], metres_per_pixel[ok]
    sigma = 0.07 + 1.2 * m
    # Close to the car many rows land on the same bit of paint. Count a metre
    # of road, not a row, as one piece of evidence.
    metres_per_row = m * (X - cam.forward) / cam.mount_height
    return X, Y, np.minimum(1.0, metres_per_row / 0.5) / sigma**2


def road_edges(mask, cam, lane_y):
    """Left and right border of the drivable area around the expected path."""
    h, w = mask.shape
    free = (mask == ROAD) | (mask == LANE)
    rows, a, b = runs(free)
    keep = b - a > 6
    rows, a, b = rows[keep], a[keep], b[keep]
    Xa, Ya = pixel_to_ground(cam, a, rows + 0.5)
    Xb, Yb = pixel_to_ground(cam, b, rows + 0.5)
    middle = lane_y(np.nan_to_num(Xa, nan=0.0))
    ok = np.isfinite(Xa) & (Xa < 30) & (Ya > middle) & (Yb < middle)
    beside = lambda col: mask[rows, np.clip(col, 0, w - 1)]
    left = ok & (a > 1) & (beside(a - 1) != MOVABLE)  # a parked car is not the edge of the road
    right = ok & (b < w - 1) & (beside(b) != MOVABLE)
    return (Xa[left], Ya[left]), (Xb[right], Yb[right])


class LaneTracker:
    """Follows one lane from frame to frame.

    Every piece of evidence becomes an equation about the four numbers
    x = (c, slope, curve, width), written as one row of H with  H @ x = value:

        paint on the left line    c + slope X + curve X^2/2 + width/2 = Y
        paint on the right line   the same with - width/2
        edge of the road          only its direction and bend count, because
                                  nobody knows how far it is from the lane

    _fit() then finds the x that agrees best with all rows and with what was
    predicted from the last frame.
    """

    #                 c     slope   curve    width
    START = np.array([0.35, 0.040, 0.003, 0.25])  # how unsure we are right after finding a lane
    DRIFT = np.array([0.030, 0.006, 0.0007, 0.008])  # how fast that grows, per square root of a metre
    BENDS_FADE = 80.0  # metres; without evidence, assume a bend straightens out
    AIM = np.radians(0.25)  # how well the camera's direction is known at best (see tilt_test.py)

    def __init__(self, cam, lane_width=3.5, edge_margin=0.35, keep_left=True):
        self.cam, self.first_width, self.edge_margin = cam, lane_width, edge_margin
        self.home = 1 if keep_left else -1  # which edge to follow on an unmarked road
        # The lanes that _search tries: every mix of offset, slope and width.
        grid = np.meshgrid(np.arange(-1.6, 1.61, 0.2), np.arange(-0.12, 0.121, 0.03), (3.0, 3.4, 3.8), indexing="ij")
        self.grid = np.stack([g.ravel() for g in grid], 1)
        self.driven = 0.0  # metres since the last frame
        self.reset()

    def reset(self):
        self.x = np.array([0.0, 0.0, 0.0, self.first_width])
        self.P = np.diag((self.START * 4) ** 2)
        self.found = False
        self.on_edge = False  # following the edge of the road, not paint
        self.bare = 0.0  # metres driven since any lane paint was matched
        self.off_road = 0.0  # metres for which this lane has been running over a field
        self.votes = 0  # frames in a row in which some other lane looked better

    def middle(self, X):
        return self.x[0] + self.x[1] * X + self.x[2] * X * X / 2

    # ------------------------------------------------------- between frames

    def predict(self, distance, turned):
        """Slide the lane by the metres driven. `turned` is how far the car
        rotated (radians), or None when nobody measured it."""
        s, fade = distance, np.exp(-distance / self.BENDS_FADE)
        F = np.array([[1, s, s * s / 2, 0], [0, 1, s, 0], [0, 0, fade, 0], [0, 0, 0, 1.0]])
        self.x = F @ self.x
        drift = self.DRIFT.copy()
        if turned is None:
            drift[1] = 0.016
        else:
            self.x[1] -= turned
            self.x[0] -= 0.5 * s * turned
        # Standing still, every picture is the same one again. Pretend to creep
        # so that the filter doesn't become certain of whatever it sees there.
        self.P = F @ self.P @ F.T + np.diag(drift**2 * max(s, 0.1))
        self.bare += s
        self.driven = s

    # --------------------------------------------------------- finding a lane

    def _support(self, lanes, X, Y, weight):
        """How much paint each candidate lane explains. lanes: rows of (c, slope, width)."""
        c, slope, width = lanes.T[..., None]
        r = Y[None] - c - slope * X[None]
        score = 0.0
        for side in (1, -1):  # both lines count, and one long line cannot win alone
            score = score + np.minimum(((np.abs(r - side * width / 2) < 0.22) * weight).sum(1), 400)
        return score

    def _search(self, X, Y, weight):
        """Try a grid of lanes and jump to the best one if it explains clearly
        more paint than the lane we are following. This is how the tracker
        starts, and how it recovers from locking on to the wrong lines."""
        near = X < 28
        X, weight = X[near], np.minimum(weight[near], 60)
        Y = Y[near] - self.x[2] * X * X / 2  # straighten out the bend we already know about
        if len(X) < 4:
            self.votes = 0
            return
        g = self.grid
        score = self._support(g, X, Y, weight) * (1 - 0.12 * np.abs(g[:, 0]) - np.abs(g[:, 1]) - 0.1 * np.abs(g[:, 2] - self.first_width))
        c, slope, width = g[int(score.argmax())]
        on_line = np.abs(np.abs(Y - c - slope * X) - width / 2) < 0.22
        # A few stray specks can line up by chance. A lane line is metres long,
        # and it is still there a few frames later.
        good = score.max() > 150 and np.ptp(X[on_line]) > 5
        now = self._support(self.x[None, [0, 1, 3]], X, Y, weight)[0] if self.found and not self.on_edge else 0.0
        self.votes = self.votes + 1 if good and score.max() > 1.4 * now + 60 * self.found else 0
        if self.votes >= (8 if self.on_edge else 4 if self.found else 1):
            self.x = np.array([c, slope, self.x[2], width])
            self.P = np.diag(self.START**2)
            self.found, self.on_edge, self.votes = True, False, 0

    def _search_edge(self, mask):
        """No paint anywhere. Follow the edge of the road on our own side, the
        way people do on an unmarked street."""
        X, Y = road_edges(mask, self.cam, lambda X: np.zeros_like(X))[0 if self.home > 0 else 1]
        if len(X) < 15 or np.ptp(X) < 6:
            return
        slope, start = np.polyfit(X, Y, 1, w=1 / (0.2 + 0.03 * X))
        c = start - self.home * (self.edge_margin + self.first_width / 2)
        if abs(c) < 1.2 and abs(slope) < 0.2:
            self.x = np.array([c, slope, 0.0, self.first_width])
            self.P = np.diag((self.START * 1.5) ** 2)
            self.found, self.on_edge = True, True

    # ---------------------------------------------- evidence, as rows of H

    @staticmethod
    def _rows(X, side):
        return np.stack([np.ones_like(X), X, X * X / 2, side / 2 * np.ones_like(X)], 1)

    def _paint_rows(self, X, Y, weight):
        """Give each bit of paint to the line it is closest to, if it is close
        enough. Also says whether each line is really there."""
        r = Y - self.middle(X)
        side = np.where(r > 0, 1.0, -1.0)
        H = self._rows(X, 0.0)
        unsure = np.sqrt(np.einsum("ij,jk,ik->i", H, self.P, H))
        gate = np.minimum(0.30 + 0.02 * X + 1.5 * unsure, 0.40 * self.x[3])
        keep = np.abs(r - side * self.x[3] / 2) < gate
        seen = []
        for s in (1, -1):
            mine = keep & (side == s)
            if mine.any() and np.ptp(X[mine]) < 1.0:
                keep &= ~mine  # scraps of a stop line are too short to be a lane line
            seen.append(bool(weight[keep & (side == s)].sum() > 40))
        return self._rows(X[keep], side[keep]), Y[keep], weight[keep], seen

    def _edge_rows(self, mask):
        """The edges of the road. Without paint they stand in for the lines.
        With paint they only say which way the road goes."""
        rows, values, weights = [np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0)]
        for side, (X, Y) in zip((1.0, -1.0), road_edges(mask, self.cam, self.middle)):
            if len(X) < 10 or np.ptp(X) < 8:
                continue
            trust = min(1.0, 12 / len(X)) / 0.35**2  # an edge is worth 12 loose measurements, however long
            if self.on_edge:
                near = np.abs(Y - side * self.edge_margin - self.middle(X) - side * self.x[3] / 2) < 0.9
                rows.append(self._rows(X[near], side))
                values.append(Y[near] - side * self.edge_margin)
                weights.append(np.full(int(near.sum()), 2 * trust))
            else:
                H = self._rows(X, 0.0)
                gap = Y - self.middle(X)
                near = np.abs(gap - np.median(gap)) < 0.6  # driveways and parked cars stick out
                if near.sum() < 10 or np.ptp(X[near]) < 8:
                    continue
                # Taking the average away removes the unknown distance between
                # lane and edge. What is left is direction and bend.
                rows.append(H[near] - H[near].mean(0))
                values.append(Y[near] - Y[near].mean())
                weights.append(np.full(int(near.sum()), trust))
        return np.concatenate(rows), np.concatenate(values), np.concatenate(weights)

    def _fit(self, H, values, weight):
        """Blend the prediction with the evidence, ignoring what doesn't fit."""
        info, x0, x = np.linalg.inv(self.P), self.x.copy(), self.x.copy()
        for _ in range(3):
            miss = values - H @ x
            w = weight / (1 + (miss * np.sqrt(weight) / 2.0) ** 2)  # the further off, the less it counts
            A = info + (H * w[:, None]).T @ H
            x = np.linalg.solve(A, info @ x0 + (H * w[:, None]).T @ values)
        self.x, self.P = x, np.linalg.inv(A)

    def _share_on_road(self, mask):
        """How much of the lane ahead lies on something one can drive on."""
        X = np.arange(6.0, 28.0)
        u, v = ground_to_pixel(self.cam, X, self.middle(X))
        h, w = mask.shape
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        under = mask[v[ok].astype(int), u[ok].astype(int)]
        under = under[under != MY_CAR]  # a wiper in the way says nothing about the road
        return float(np.isin(under, (ROAD, LANE, MOVABLE)).mean()) if len(under) > 5 else 1.0

    # --------------------------------------------------------- one new frame

    def update(self, mask, look=15.0):
        X, Y, weight = paint_points(mask, self.cam)
        self._search(X, Y, weight)
        if not self.found:
            self._search_edge(mask)

        seen = [False, False]
        if self.found:
            evidence = [self._edge_rows(mask)]
            if not self.on_edge:
                *paint, seen = self._paint_rows(X, Y, weight)
                evidence.append(paint)
                # A short gap is a junction, so carry on from memory. After 30 m
                # the paint has simply run out. Then follow the edges of the
                # road until _search finds proper lines again.
                self.bare = 0.0 if any(seen) else self.bare
                self.on_edge = self.bare > 30
            H, values, weights = (np.concatenate(part) for part in zip(*evidence))
            if len(values) >= 6:
                self._fit(H, values, weights)
        self.x[3] = np.clip(self.x[3], 2.6, 4.3)
        self.x[2] = np.clip(self.x[2], -0.04, 0.04)

        # A lane that runs into a field is wrong, however sure the filter is.
        # Drop it and start again from the edge of the road.
        lost = self.found and not any(seen) and self._share_on_road(mask) < 0.75
        self.off_road = self.off_road + self.driven if lost else 0.0
        if self.off_road > 4:
            self.reset()
            self._search_edge(mask)

        # Crossed a line? Then the lane we are in now is the next one over.
        if abs(self.x[0]) > self.x[3] / 2 + 0.2:
            self.x[0] -= np.sign(self.x[0]) * self.x[3]

        h = self._rows(np.array([look]), 0.0)[0]
        spread = float(np.sqrt(h @ self.P @ h + (self.AIM * look) ** 2)) if self.found else 9.9
        if spread > 2.5:
            self.reset()
        return Lane(*map(float, self.x), spread=spread, look=look, left=seen[0], right=seen[1], by_edge=self.on_edge)
