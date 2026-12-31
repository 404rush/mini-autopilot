"""Draws the pilot's thinking on top of the picture: lane, path, gap, steering."""
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pilot.config import LANE, MOVABLE, MY_CAR, ROAD, fit
from pilot.ground import BirdsEye, ground_to_pixel
from pilot.lanes import paint_points

# Blue, green, red (OpenCV's order)
INK, PANEL, TEXT, DIM = (18, 16, 15), (28, 25, 23), (232, 236, 240), (140, 146, 152)
PATH, LINE, WARN, HUMAN = (170, 214, 58), (250, 246, 240), (66, 132, 250), (235, 235, 235)


def rgb(c):
    return c[::-1]


class Dashboard:
    def __init__(self, cfg, title="", size=(1280, 720)):
        self.W, self.H = size
        self.view_w = self.H * 4 // 3
        self.side = self.W - self.view_w
        self.cam = cfg.camera.resized(self.view_w, self.H)
        self.cfg, self.title = cfg, title
        self.level = self.cam
        self.font = {s: ImageFont.load_default(size=s) for s in (15, 17, 22, 46)}
        self.trail = []

    def draw(self, frame, cmd, speed, human=None, note=""):
        """frame: BGR picture. human: the real driver's steering wheel angle in
        degrees, if known."""
        # Draw with the tilt the pilot works with, or everything floats on hills.
        self.cam = replace(self.level, pitch=self.level.pitch + cmd.tilt)
        self.map = BirdsEye(self.cam, (2.0, 46.0), 7.0, (self.side, 400))
        cam, lane = self.cam, cmd.lane
        big = fit(frame, (cam.width, cam.height))
        out = np.full((self.H, self.W, 3), INK, np.uint8)
        view = big.copy()  # `big` stays clean for the top-down map
        mask = cv2.resize(cmd.mask, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST)
        for cls, colour, k in ((ROAD, (150, 96, 40), 0.16), (LANE, (60, 60, 240), 0.55), (MOVABLE, (90, 220, 60), 0.35)):
            m = mask == cls
            if m.any():
                view[m] = (view[m] * (1 - k) + np.float32(colour) * k).astype(np.uint8)
        behind = view.copy()
        self._ribbon(view, lane, WARN if cmd.takeover else PATH)
        hidden = (mask == MOVABLE) | (mask == MY_CAR)
        view[hidden] = behind[hidden]  # the path runs behind other vehicles and under our own bonnet
        if cmd.lead is not None:
            self._bracket(view, lane, cmd.lead)
        out[:, : self.view_w] = view
        self._birds_eye(out, big, cmd)
        self._numbers(out, cmd, speed, human, note)
        return out

    def _pixels(self, X, Y):
        u, v = ground_to_pixel(self.cam, X, Y)
        return np.stack([u, v], 1)

    def _ribbon(self, view, lane, colour):
        X = np.linspace(5.0, 42.0, 38)
        left, right = self._pixels(X, lane.y(X, 0.85)), self._pixels(X, lane.y(X, -0.85))
        layer = view.copy()
        for i in range(len(X) - 1):
            quad = np.array([left[i], left[i + 1], right[i + 1], right[i]])
            if np.isfinite(quad).all():
                cv2.fillConvexPoly(layer, np.int32(quad * 16), colour, cv2.LINE_8, 4)
        fade = np.clip(np.linspace(0.62, 0.05, len(X)), 0, 1)
        rows = np.clip(np.interp(np.arange(view.shape[0]), left[::-1, 1], fade[::-1]), 0, 1).astype(np.float32)[:, None, None]
        view[:] = (view + (layer.astype(np.float32) - view) * rows).astype(np.uint8)
        for side, seen in () if lane.by_edge else ((1, lane.left), (-1, lane.right)):
            pts = self._pixels(X, lane.y(X, side * lane.width / 2))
            pts = np.int32(pts[np.isfinite(pts).all(1)] * 16)
            if seen:
                cv2.polylines(view, [pts], False, LINE, 3, cv2.LINE_AA, 4)
            else:  # remembered, not seen
                for a, b in zip(pts[::2], pts[1::2]):
                    cv2.line(view, tuple(map(int, a)), tuple(map(int, b)), DIM, 2, cv2.LINE_AA, 4)
        aim = self._pixels(np.array([lane.look]), lane.y(np.array([lane.look])))[0]
        if np.isfinite(aim).all():
            cv2.circle(view, tuple(int(a) for a in aim), 8, LINE, 2, cv2.LINE_AA)

    def _bracket(self, view, lane, lead):
        X = lead.gap + self.cfg.car.nose
        if not 5 < X < 85:
            return
        a, b = self._pixels(np.array([X, X]), lane.y(np.array([X, X])) + np.array([0.95, -0.95]))
        if not np.isfinite([a, b]).all():
            return
        a, b = tuple(int(k) for k in a), tuple(int(k) for k in b)
        cv2.line(view, a, b, WARN, 4, cv2.LINE_AA)
        for p in (a, b):
            cv2.line(view, p, (p[0], p[1] - 14), WARN, 4, cv2.LINE_AA)

    def _birds_eye(self, out, big, cmd):
        """What the pilot believes, in metres: dots are paint it measured."""
        lane, m = cmd.lane, self.map
        w, h = m.size
        top = (m.warp(big, borderValue=PANEL).astype(np.float32) * 0.42).astype(np.uint8)
        for metres in (10, 20, 30, 40):
            _, row = m.to_map(metres, 0)
            cv2.line(top, (0, int(row)), (w, int(row)), (70, 66, 62), 1)
        small = self.cfg.camera.resized(cmd.mask.shape[1], cmd.mask.shape[0])
        small = replace(small, pitch=small.pitch + cmd.tilt)
        PX, PY, _ = paint_points(cmd.mask, small)
        for c, r in zip(*m.to_map(PX, PY)):
            cv2.circle(top, (int(c), int(r)), 2, (90, 90, 255), -1, cv2.LINE_AA)
        X = np.linspace(3, 45, 30)
        curve = lambda off: np.int32(np.stack(m.to_map(X, lane.y(X, off)), 1) * 16)
        cv2.polylines(top, [curve(0)], False, WARN if cmd.takeover else PATH, 5, cv2.LINE_AA, 4)
        for side in (1, -1):
            cv2.polylines(top, [curve(side * lane.width / 2)], False, LINE, 2, cv2.LINE_AA, 4)
        if cmd.lead is not None and cmd.lead.gap < 42:
            g = cmd.lead.gap + self.cfg.car.nose
            c0, r0 = m.to_map(g, lane.y(g) + 0.9)
            c1, r1 = m.to_map(g + 3.5, lane.y(g) - 0.9)
            cv2.rectangle(top, (int(c0), int(r1)), (int(c1), int(r0)), WARN, 2, cv2.LINE_AA)
        out[0:h, self.view_w :] = top

    def _numbers(self, out, cmd, speed, human, note):
        x0, y0 = self.view_w, self.map.size[1]
        panel = Image.new("RGB", (self.side, self.H - y0), rgb(PANEL))
        d = ImageDraw.Draw(panel)
        text = lambda x, y, s, size, c=TEXT, anchor="la": d.text((x, y), s, fill=rgb(c), font=self.font[size], anchor=anchor)
        text(20, 14, f"{speed * 3.6:.0f}", 46)
        text(22, 66, "km/h", 17, DIM)
        text(20, 100, f"{cmd.lead.gap:.0f} m" if cmd.lead else "nothing", 22, WARN if cmd.lead else TEXT)
        text(20, 128, "to the vehicle ahead" if cmd.lead else "seen in the way", 15, DIM)
        # A steering wheel that turns with the command.
        turn, cx, cy, r = -np.degrees(cmd.steer) * self.cfg.car.steer_ratio, self.side - 74, 66, 44
        colour = rgb(WARN if cmd.takeover else PATH)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=6)
        for spoke in (0, 125, 235):
            a = np.radians(spoke + turn - 90 + 90)
            d.line([cx, cy, cx + (r - 4) * np.cos(a + np.pi / 2), cy + (r - 4) * np.sin(a + np.pi / 2)], fill=colour, width=6)
        text(cx, cy + r + 10, f"{round(-turn):+d}°" if round(turn) else "0°", 17, DIM, "ma")

        if human is not None:  # pilot against the person who really drove
            self.trail = (self.trail + [(-turn, human)])[-200:]
            gx, gy, gw, gh = 20, 168, self.side - 40, 84
            t = np.array(self.trail)
            top = max(15, 5 * int(np.ceil(np.abs(t).max() / 5)))  # degrees at the top of the graph
            d.line([gx, gy + gh / 2, gx + gw, gy + gh / 2], fill=(70, 72, 74))
            text(gx, gy - 4, f"+{top}°", 15, DIM)
            text(gx, gy + gh + 4, f"-{top}°", 15, DIM, "ld")
            for k, c in ((1, HUMAN), (0, PATH)):
                pts = [(gx + gw * (i + 200 - len(t)) / 200, gy + gh / 2 - gh / 2 * v / top) for i, v in enumerate(t[:, k])]
                if len(pts) > 1:
                    d.line(pts, fill=rgb(c), width=3)
            text(20, gy + gh + 6, "steering wheel, last 10 s:", 15, DIM)
            text(196, gy + gh + 6, "pilot", 15, PATH)
            text(236, gy + gh + 6, "human", 15, HUMAN)
        else:
            state = "Take over, please" if cmd.takeover else ("Both lines seen" if cmd.lane.left and cmd.lane.right else
                    "One line seen" if cmd.lane.left or cmd.lane.right else
                    "Following road edge" if cmd.lane.by_edge else "Lines from memory")
            text(20, 176, state, 22, WARN if cmd.takeover else TEXT)
            text(20, 206, f"lane {cmd.lane.width:.1f} m wide, {abs(cmd.lane.c) * 100:.0f} cm {'right' if cmd.lane.c > 0 else 'left'} of centre", 15, DIM)
        text(20, self.H - y0 - 34, note or self.title, 17, DIM)
        out[y0:, x0:] = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
