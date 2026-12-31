"""Draws what the car's camera would see, plus the perfect answer key.

render() returns two pictures: the camera frame, and a mask saying which class
every pixel belongs to. Labelling one real photo by hand takes a person many
minutes. Here the labels are free, because the renderer already knows what it
painted.

The road is drawn per pixel: each pixel below the horizon is traced to its spot
on the ground (see pilot/ground.py), and that spot is looked up in road
coordinates. Everything that stands up is a set of flat polygons, drawn from
far to near.
"""
import cv2
import numpy as np

from pilot.config import LANE, MOVABLE, MY_CAR, ROAD, UNDRIVABLE
from pilot.ground import ground_to_pixel, horizon_row, pixel_to_ground
from sim.world import SIZE

VIEW = 170  # metres
PANO = 4096  # pixels for a full turn


def noise(rng, h, w, cell, octaves=4, stretch=1.0):
    """Smooth random texture that repeats without a seam, roughly -1..1."""
    out = np.zeros((h, w), np.float32)
    for o in range(octaves):
        gh, gw = max(2, int(h / cell * stretch)) * 2**o, max(2, int(w / cell)) * 2**o
        grid = np.pad(rng.standard_normal((gh, gw)).astype(np.float32), 2, mode="wrap")
        big = cv2.resize(grid, (int(w * (gw + 4) / gw), int(h * (gh + 4) / gh)), interpolation=cv2.INTER_CUBIC)
        y, x = int(2 * h / gh), int(2 * w / gw)
        out += big[y : y + h, x : x + w] / 2**o
    return out / 1.6


def paint_coverage(s, foot, on, off):
    """How much of a pixel that spans `foot` metres of road is dash, not gap."""
    if off == 0:
        return 1.0
    period = on + off
    painted_up_to = lambda a: np.floor(a / period) * on + np.minimum(np.mod(a, period), on)
    return (painted_up_to(s + foot / 2) - painted_up_to(s - foot / 2)) / foot


class Renderer:
    def __init__(self, cam, seed=0, hood=0.07):
        self.cam, self.hood = cam, hood
        rng = np.random.default_rng(seed)
        W, H = cam.width, cam.height
        self.top = int(np.clip(np.ceil(horizon_row(cam)) + 1, 0, H - 2))
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(self.top, H) + 0.5)
        X, Y = pixel_to_ground(cam, u, v)
        X, Y = np.nan_to_num(X, nan=1e4), np.nan_to_num(Y, nan=0.0)
        self.X, self.Y = np.clip(X, 0, 1e4).astype(np.float32), Y.astype(np.float32)
        depth = np.maximum(self.X - cam.forward, 0.5)
        self.foot_d = depth / cam.focal  # metres of road covered by one pixel, sideways
        self.foot_s = np.maximum(depth**2 / cam.focal / cam.mount_height, 0.02)  # and lengthways
        self.fine = np.clip(1.1 - depth / 40, 0, 1)  # texture blurs out with distance

        self.grain = noise(rng, 1024, 1024, 6, 3)
        self.patches = noise(rng, 1024, 1024, 160, 4)
        self.tone = rng.uniform(0.75, 1.15)
        self.warm = rng.uniform(0, 1)  # green verge .. dry dusty verge
        self.sky = self._backdrop(rng)
        self.trees = [self._tree(rng) for _ in range(5)]
        self.props = [(s, side, rng.uniform(1.5, 9), int(rng.integers(8)), rng.uniform(0.75, 1.35))
                      for side in (-1, 1) for s in np.cumsum(rng.uniform(5, 26, 420))]
        g = np.exp(-(np.linspace(-2.6, 2.6, 65) ** 2)).astype(np.float32)
        self.blob = np.outer(g, g)
        self.exposure, self.rng = 1.0, np.random.default_rng(seed + 1)
        self.drops = rng.random((60, 3))

    # ---------------------------------------------------------------- scenery

    def _backdrop(self, rng):
        """Sky, hills, buildings and a tree line, wrapped around the horizon."""
        h = max(self.top, 2)
        up = np.linspace(1, 0, h, dtype=np.float32)[:, None]  # 1 at the top, 0 at the horizon
        cloud = np.clip(noise(rng, h, PANO, 420, 5, stretch=5.0) * 1.1 + rng.uniform(-0.5, 0.5), 0, 1)[..., None] * np.minimum(1, up * 2)[..., None]
        low, high = np.array([225, 218, 208], np.float32), np.array([205, 160, 105], np.float32)
        img = low + (high - low) * up[..., None] ** 0.8
        img = img + (np.array([238, 236, 234], np.float32) - img) * cloud * 0.85
        rows = np.arange(h)[:, None]
        scale = self.cam.focal / 470
        for height, rough, colour in ((34, 700, (196, 186, 168)), (20, 330, (156, 164, 146))):
            ridge = h - scale * height * (0.55 + 0.45 * noise(rng, 8, PANO, rough, 4)[0])
            img[rows[:, 0]] = np.where((rows > ridge)[..., None], np.float32(colour), img)
        for _ in range(rng.integers(8, 40)):
            x, bw, bh = int(rng.integers(PANO - 90)), int(rng.integers(14, 60) * scale), int(rng.integers(8, 42) * scale)
            shade = float(rng.uniform(120, 200))
            y = max(h - bh, 0)
            img[y:, x : x + bw] = (shade * 0.97, shade, shade * 1.02)
            img[y + 3 :: 6, x + 2 : x + bw - 2 : 5] = shade * 0.6
        ridge = h - scale * (7 + 6 * noise(rng, 8, PANO, 70, 5)[0])
        leaf = 1 + 0.35 * noise(rng, h, PANO, 14, 3)[..., None]
        img = np.where((rows > ridge)[..., None], np.float32((62, 92, 78)) * leaf, img)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _tree(self, rng):
        """A tree as a small picture with transparency."""
        img = np.zeros((256, 192, 4), np.uint8)
        cv2.fillConvexPoly(img, np.int32([[88, 256], [104, 256], [100, 120], [92, 120]]), (48, 62, 78, 255), cv2.LINE_AA)
        base = np.array([rng.uniform(38, 62), rng.uniform(85, 125), rng.uniform(62, 105)])
        for i in range(150):
            a, r = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1))
            x, y = 96 + 66 * r * np.cos(a), 88 + 68 * r * np.sin(a)
            light = 0.62 + 0.5 * (1 - y / 170) + rng.uniform(-0.12, 0.12)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(8, 22)), (*(base * light), 255), -1, cv2.LINE_AA)
        return img

    # --------------------------------------------------------------- one frame

    def render(self, world, dt=0.05):
        cam, wx = self.cam, world.weather
        W, H, top = cam.width, cam.height, self.top
        day = wx.daylight
        self.road, self.world, self.day = world.road, world, day
        self.ambient = 0.10 + 0.90 * day
        self.reach = 1e4 if wx.fog <= 0 and wx.rain <= 0 else 60 / (wx.fog**1.5 + 0.12 * wx.rain + 1e-3)
        self.haze = np.array([205, 203, 200]) * (0.12 + 0.88 * day) * (1 - 0.25 * wx.rain)

        # The road centre line ahead, seen from the car.
        i0 = int(world.s) - 4
        i = np.arange(max(i0, 0), min(i0 + VIEW + 30, len(world.road.x) - 1))
        dx, dy = world.road.x[i] - world.x, world.road.y[i] - world.y
        c, s = np.cos(world.yaw), np.sin(world.yaw)
        ahead, left, turn = dx * c + dy * s, -dx * s + dy * c, world.road.heading[i] - world.yaw
        stop = np.argmax(np.abs(turn) > 1.25) or len(i)  # past this the road doubles back out of view
        self.line = (ahead[:stop], left[:stop], turn[:stop], i[:stop].astype(float))

        img = np.empty((H, W, 3), np.uint8)
        mask = np.full((H, W), UNDRIVABLE, np.uint8)
        img[:top] = self._sky(world, top)
        ground, ground_mask = self._ground(world, img)
        img[top:], mask[top:] = ground, ground_mask
        self.img, self.mask = img, mask
        self._things(world)
        self._tip(world.tip)
        self._hood()
        self._lens(world, dt)
        return self.img, self.mask

    def _sky(self, world, rows):
        cam = self.cam
        across = np.arctan((np.arange(cam.width) - cam.width / 2) / cam.focal)
        col = (((world.yaw + cam.yaw - across) / (2 * np.pi)) % 1.0 * PANO).astype(np.float32)
        sky = self.sky[:rows][:, np.minimum(col.astype(int), PANO - 1)]
        wx = world.weather
        if self.day < 1 or wx.rain or wx.fog:
            flat = np.float32([196, 192, 188])
            grey = min(1.0, wx.rain * 0.85 + wx.fog)
            out = sky.astype(np.float32) * (1 - grey) + flat * grey
            night = np.linspace(0.05, 0.16, rows, dtype=np.float32)[:, None, None] * np.float32([1.25, 1.0, 0.85])
            out *= self.day + (1 - self.day) * night
            sky = np.clip(out, 0, 255).astype(np.uint8)
        return sky

    def _ground(self, world, img):
        road, wx = world.road, world.weather
        X, Y = self.X, self.Y
        ahead, left, turn, along = self.line
        flat = X.ravel()
        yc = np.interp(flat, ahead, left).reshape(X.shape).astype(np.float32)
        tc = np.interp(flat, ahead, turn).reshape(X.shape).astype(np.float32)
        sc = np.interp(flat, ahead, along).reshape(X.shape).astype(np.float32)
        cos = np.cos(tc)
        d, s = (Y - yc) * cos, sc + (Y - yc) * np.sin(tc)
        beyond = X > ahead[-1]

        # Textures, looked up in road coordinates so that they stream past.
        # remap needs float32 for both maps and silently draws noise otherwise.
        s0, wide = float(along[0]), np.clip(d, -400, 400).astype(np.float32)

        def look(texture, k):  # k = texture pixels per metre
            down = ((s - s0) * k + (s0 * k) % 1024).astype(np.float32)
            return cv2.remap(texture, wide * k, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        grain, patch = look(self.grain, 40.0) * self.fine, look(self.patches, 9.0)

        foot_d, foot_s = self.foot_d / np.maximum(cos, 0.3), self.foot_s
        edge = lambda dist: np.clip(dist / foot_d + 0.5, 0, 1)  # soft edge, one pixel wide
        edge_s = lambda dist: np.clip(dist / foot_s + 0.5, 0, 1)
        on_road = edge(road.left_edge + road.shoulder - d) * edge(d - road.right_edge + road.shoulder)
        crossing = np.zeros_like(on_road)
        for a, b in road.junctions:  # the side road, which runs off to both sides
            if a < s0 + VIEW and b > s0:
                crossing = np.maximum(crossing, edge_s(s - a) * edge_s(b - s))
        on_road = np.maximum(on_road, crossing)
        on_road[beyond] = 0
        wheel = np.exp(-(((np.abs(np.mod(d + road.lane_width / 2, road.lane_width) - road.lane_width / 2) - 0.8) / 0.28) ** 2))
        tar = self.tone * (98 + 9 * patch + 11 * grain - 7 * wheel) * (1 - 0.30 * wx.rain)
        verge = np.float32([70, 118, 108]) * (1 - self.warm) + np.float32([104, 140, 160]) * self.warm
        dirt = (1 + 0.16 * patch + 0.20 * grain)[..., None] * verge * (1 - 0.25 * wx.rain)
        colour = dirt + (tar[..., None] * np.float32([1.02, 1.0, 0.985]) - dirt) * on_road[..., None]

        label = np.where(on_road > 0.5, ROAD, UNDRIVABLE).astype(np.uint8)
        flat_colour, flat_label = colour.reshape(-1, 3), label.reshape(-1)
        for ln in road.lines:
            across = (ln.width / 2 - np.abs(d - ln.d)) / foot_d + 0.5
            at = np.flatnonzero((across > 0) & ~beyond)  # only the few pixels near this line
            pick = lambda a: a.reshape(-1)[at]
            cover = np.minimum(pick(across), 1) * np.minimum(1, ln.width / pick(foot_d)) * paint_coverage(pick(s), pick(foot_s), ln.on, ln.off)
            worn = wx.paint * 1.5 - 0.5 + 0.45 * pick(patch) + 0.35 * pick(grain) if wx.paint < 1 else 0.95 + 0.12 * pick(grain)
            cover = cover * np.clip(worn, 0, 1) * (1 - pick(crossing))
            paint = np.float32([90, 190, 225]) if ln.yellow else np.float32([222, 226, 228])
            flat_colour[at] += (paint - flat_colour[at]) * (0.92 * cover)[:, None]
            flat_label[at[(cover > 0.22) & (pick(on_road) > 0.5)]] = LANE

        for a, _ in road.junctions:  # a stop line across our lane. comma10k counts it as road
            if s0 < a < s0 + VIEW:
                bar = edge_s(0.2 - np.abs(s - a + 1.5)) * np.minimum(1, 0.4 / foot_s) * edge(road.lane_width / 2 - 0.2 - np.abs(d))
                colour += (np.float32([222, 226, 228]) - colour) * (0.85 * bar * np.clip(wx.paint * 1.3, 0, 1))[..., None]

        light = self._light_at(X, Y, s)
        colour *= light[..., None] if light.ndim == 2 else light
        if wx.rain > 0 or wx.fog > 0:
            if wx.rain > 0:  # wet tar mirrors the sky, more so at a shallow angle
                rows = X.shape[0]
                flip = img[: self.top][::-1]
                flip = cv2.resize(cv2.blur(flip, (3, 31)), (X.shape[1], rows))
                shine = (wx.rain * 0.45 * np.clip(self.X / 45, 0.05, 1) * (0.8 + 0.5 * patch) * on_road)[..., None]
                colour += (flip.astype(np.float32) - colour) * np.clip(shine, 0, 0.75)
            veil = (1 - np.exp(-X / self.reach))[..., None]
            colour += (self.haze.astype(np.float32) - colour) * veil
        else:
            veil = np.clip((X - 60) / 500, 0, 0.55)[..., None]
            colour += (self.haze.astype(np.float32) * 0.95 - colour) * veil
        return np.clip(colour, 0, 255).astype(np.uint8), label

    def _light_at(self, X, Y, s):
        """Brightness of a spot on the ground: daylight, headlights, tunnel lamps."""
        light = np.full(np.shape(X), self.ambient, np.float32)
        for a, b in self.world.weather.tunnels:
            inside = np.clip((s - a) / 3, 0, 1) * np.clip((b - s) / 3, 0, 1)
            lamps = 0.30 + 0.14 * np.cos(2 * np.pi * s / 12)
            light += (np.minimum(lamps, 0.45) - light) * inside * (light > lamps)
        if self.day < 0.6:
            far = np.maximum(X - 3.5, 0.1)
            beam = np.exp(-((np.arctan2(Y, far + 1.5) / 0.42) ** 2)) * np.minimum(1, far / 3) / (1 + (far / 24) ** 2)
            light += (1 - self.day) * 0.85 * beam
        return light.astype(np.float32)

    # ------------------------------------------------------- things that stand

    def _place(self, s, d):
        """Road coordinates to car coordinates (X, Y, heading)."""
        x, y, h = self.world.road.at(s, d)
        dx, dy = x - self.world.x, y - self.world.y
        c, si = np.cos(self.world.yaw), np.sin(self.world.yaw)
        return dx * c + dy * si, -dx * si + dy * c, h - self.world.yaw

    def _shade(self, colour, X, Y, s, k=1.0):
        light = float(self._light_at(np.array([[X]]), np.array([[Y]]), np.array([[s]]))[0, 0])
        c = np.asarray(colour, float) * min(light * k, 1.25)
        return tuple(float(a) for a in c + (self.haze - c) * (1 - np.exp(-max(X, 0) / self.reach)))

    def _poly(self, pts3, colour, label=None):
        u, v = ground_to_pixel(self.cam, *np.asarray(pts3, float).T)
        if np.isnan(u).any():
            return
        p = np.stack([u, v], 1)
        if np.abs(p).max() > 2e4:
            return
        p = np.round(p * 16).astype(np.int32)
        cv2.fillConvexPoly(self.img, p, colour, cv2.LINE_AA, 4)
        if label is not None:
            cv2.fillConvexPoly(self.mask, p, int(label), cv2.LINE_8, 4)

    def _things(self, world):
        here, road = world.s, world.road
        jobs = []
        for s, side, off, kind, size in self.props:
            if here + 4 < s < here + VIEW - 25:
                if any(a - 3 < s < b + 3 for a, b in road.junctions):
                    continue
                d = (road.left_edge + road.shoulder + off) if side > 0 else (road.right_edge - road.shoulder - off - (0 if road.oncoming else 2.5))
                jobs.append((s, self._prop, (s, d, kind, size)))
        if not road.oncoming:  # a divided road has a striped kerb in the middle
            for s in np.arange(np.floor(here + 3), here + 85, 2.0):
                jobs.append((s, self._kerb, (s, road.right_edge - road.shoulder)))
        for a, b in world.weather.tunnels:
            for s in np.arange(max(a, np.floor(here / 4) * 4), min(b, here + VIEW - 30), 4.0):
                jobs.append((s + 2, self._tunnel, (s, s + 4, a)))
        for v in world.traffic:
            if here + 3 < v.s < here + VIEW - 25:
                jobs.append((v.s, self._vehicle, (v,)))
        for _, draw, args in sorted(jobs, key=lambda j: -j[0]):
            draw(*args)

    def _prop(self, s, d, kind, size):
        if any(a - 3 < s < b + 3 for a, b in self.world.weather.tunnels):
            return
        X, Y, _ = self._place(s, d)
        if X < 4:
            return
        if kind < 5:  # tree
            self._sprite(self.trees[kind], X, Y, s, 6.5 * size)
        elif kind < 7:  # lamp post
            grey = self._shade((120, 122, 124), X, Y, s, 0.8)
            for z0, z1, w in ((0, 6.5, 0.07),):
                self._poly([(X, Y - w, z0), (X, Y + w, z0), (X, Y + w, z1), (X, Y - w, z1)], grey, UNDRIVABLE)
            arm = 1.4 if Y < 0 else -1.4
            self._poly([(X, Y, 6.4), (X, Y + arm, 6.55), (X, Y + arm, 6.7), (X, Y, 6.55)], grey, UNDRIVABLE)
            if self.day < 0.4:
                self._glow(X, Y + arm, 6.4, 0.9, (150, 215, 255), 0.9)
        else:  # milestone, white with a yellow top
            for z0, z1, c in ((0, 0.75, (225, 228, 230)), (0.75, 1.05, (40, 190, 235))):
                self._poly([(X, Y - 0.22, z0), (X, Y + 0.22, z0), (X, Y + 0.22, z1), (X, Y - 0.22, z1)], self._shade(c, X, Y, s), UNDRIVABLE)

    def _sprite(self, pic, X, Y, s, height):
        u, v = ground_to_pixel(self.cam, X, Y)
        k = self.cam.focal * height / max(X - self.cam.forward, 1) / pic.shape[0]
        w, h = pic.shape[1] * k, pic.shape[0] * k
        x0, y0, x1, y1 = u - w / 2, v - h, u + w / 2, v
        W, H = self.cam.width, self.cam.height
        a0, b0, a1, b1 = max(int(x0), 0), max(int(y0), 0), min(int(x1) + 1, W), min(int(y1) + 1, H)
        if a1 - a0 < 1 or b1 - b0 < 1:
            return
        M = np.float32([[k, 0, x0 - a0], [0, k, y0 - b0]])
        src = pic if k > 0.3 else cv2.blur(pic, (int(0.7 / k) | 1,) * 2)
        patch = cv2.warpAffine(src, M, (a1 - a0, b1 - b0), flags=cv2.INTER_LINEAR)
        alpha = patch[..., 3:].astype(np.float32) / 255
        tint = np.float32(self._shade((255, 255, 255), X, Y, s)) / 255
        fade = 1 - np.exp(-max(X, 0) / self.reach)
        body = patch[..., :3].astype(np.float32) * min(float(tint.mean() * 1.0), 1.1) * (1 - fade) + np.float32(self.haze) * fade * alpha
        view = self.img[b0:b1, a0:a1]
        view[:] = np.clip(view * (1 - alpha) + body * np.where(alpha > 0, 1, 0), 0, 255).astype(np.uint8)
        self.mask[b0:b1, a0:a1][alpha[..., 0] > 0.5] = UNDRIVABLE

    def _kerb(self, s, d):
        (Xa, Ya, _), (Xb, Yb, _) = self._place(s, d), self._place(s + 2.0, d)
        if Xa < self.cam.forward + 0.6:
            return
        colour = (30, 30, 32) if int(s / 2) % 2 else (45, 190, 230)
        self._poly([(Xa, Ya, 0), (Xb, Yb, 0), (Xb, Yb, 0.3), (Xa, Ya, 0.3)], self._shade(colour, Xa, Ya, s), UNDRIVABLE)
        self._poly([(Xa, Ya, 0.3), (Xb, Yb, 0.3), (Xb, Yb - 0.4, 0.3), (Xa, Ya - 0.4, 0.3)], self._shade(colour, Xa, Ya, s, 1.15), UNDRIVABLE)

    def _tunnel(self, s0, s1, start):
        road = self.world.road
        L, R, top = road.left_edge + 1.0, road.right_edge - 1.0, 5.2
        near = max(s0, self.world.s + self.cam.forward + 0.8)
        if near >= s1:
            return
        corner = lambda s, d, z: (*self._place(s, d)[:2], z)
        glow = 0.75 + 0.25 * np.cos(2 * np.pi * s0 / 12)
        for d, k in ((L, 0.62), (R, 0.70)):
            for z0, z1, c in ((0, 1.1, (105, 108, 112)), (1.1, top, (150, 156, 160))):
                self._poly([corner(near, d, z0), corner(s1, d, z0), corner(s1, d, z1), corner(near, d, z1)], tuple(a * k * glow * 0.62 for a in c), UNDRIVABLE)
        self._poly([corner(near, L, top), corner(s1, L, top), corner(s1, R, top), corner(near, R, top)], (52, 54, 57), UNDRIVABLE)
        if int(s0 / 4) % 3 == 0:
            m = (L + R) / 2
            self._poly([corner(near, m + 0.5, top - 0.02), corner(s1, m + 0.5, top - 0.02), corner(s1, m - 0.5, top - 0.02), corner(near, m - 0.5, top - 0.02)], (205, 240, 252), UNDRIVABLE)
        if s0 - start < 4 and start > self.world.s + 3:  # the portal, seen from outside
            shade = self._shade((150, 156, 160), *self._place(start, 0)[:2], start - 5)
            for a, b, z0, z1 in ((L + 14, L, 0, 8.5), (R, R - 14, 0, 8.5), (L, R, top, 8.5)):
                self._poly([corner(start, a, z0), corner(start, b, z0), corner(start, b, z1), corner(start, a, z1)], shade, UNDRIVABLE)

    # --------------------------------------------------------------- vehicles

    def _vehicle(self, v):
        X, Y, turn = self._place(v.s, v.d)
        if X < 3.5:
            return
        if v.direction < 0:
            turn += np.pi
        c, si = np.cos(turn), np.sin(turn)
        world3 = lambda p: np.stack([X + p[:, 0] * c - p[:, 1] * si, Y + p[:, 0] * si + p[:, 1] * c, p[:, 2]], 1)
        eye = np.array([self.cam.forward, 0, self.cam.mount_height])
        shade = lambda colour, k=1.0: self._shade(colour, X - 1.5, Y, v.s, k)
        braking, night = v.accel < -0.4, self.day < 0.5
        l, w = SIZE[v.kind]

        # Contact shadow: without one, things look as if they float.
        for grow, k in ((0.25, 0.75), (0.05, 0.55)):
            r = np.array([[-l / 2 - grow, w / 2 + grow, 0], [-l / 2 - grow, -w / 2 - grow, 0], [l / 2 + grow, -w / 2 - grow, 0], [l / 2 + grow, w / 2 + grow, 0]])
            self._poly(world3(r), shade((60, 60, 60), k))

        def box(x0, x1, half, z0, z1, colour, taper=(0, 0, 0), rear=(), front=()):
            """A box whose roof can be smaller than its floor."""
            tr, tf, ts = taper
            b = np.array([[x0, half, z0], [x0, -half, z0], [x1, -half, z0], [x1, half, z0]])
            t = np.array([[x0 + tr, half - ts, z1], [x0 + tr, -half + ts, z1], [x1 - tf, -half + ts, z1], [x1 - tf, half - ts, z1]])
            faces = [((b[0], b[1], t[1], t[0]), 0.86, rear), ((b[2], b[3], t[3], t[2]), 0.9, front),
                     ((b[3], b[0], t[0], t[3]), 0.72, ()), ((b[1], b[2], t[2], t[1]), 0.98, ()), ((t[0], t[1], t[2], t[3]), 1.12, ())]
            for f, k, extras in faces:
                q = world3(np.array(f))
                n = np.cross(q[1] - q[0], q[3] - q[0])
                if np.dot(n, eye - q[0]) <= 0:
                    continue
                self._poly(q, shade(colour, k), MOVABLE)
                for a0, a1, b0, b1, col, lit in extras:  # details, as fractions of the face
                    at = lambda a, bb: (q[0] * (1 - a) + q[1] * a) * (1 - bb) + (q[3] * (1 - a) + q[2] * a) * bb
                    self._poly(np.array([at(a0, b0), at(a1, b0), at(a1, b1), at(a0, b1)]), tuple(map(float, col)) if lit else shade(col), MOVABLE)

        dark, glass = (28, 28, 30), (74, 62, 52)
        red = (40, 40, 245) if braking else ((36, 34, 190) if night else (44, 42, 160))
        tail = lambda a0, a1, b0, b1: [(a0, a1, b0, b1, red, night or braking), (1 - a1, 1 - a0, b0, b1, red, night or braking)]
        lamps = [(0.05, 0.22, 0.5, 0.75, (250, 252, 255), True), (0.78, 0.95, 0.5, 0.75, (250, 252, 255), True)] if night else [(0.05, 0.22, 0.5, 0.75, (215, 222, 226), False), (0.78, 0.95, 0.5, 0.75, (215, 222, 226), False)]
        if v.kind == "car":
            for x in (-1.25, 1.25):
                box(x - 0.31, x + 0.31, w / 2 - 0.02, 0.0, 0.62, dark)
            box(-l / 2, l / 2, w / 2, 0.24, 0.86, v.colour, (0.05, 0.1, 0.04),
                rear=tail(0.02, 0.2, 0.55, 0.9) + [(0.0, 1.0, 0.0, 0.24, dark, False), (0.37, 0.63, 0.36, 0.58, (225, 228, 230), False)], front=lamps)
            box(-l / 2 + 0.1, 1.1, w / 2 - 0.06, 0.86, 1.44, v.colour, (0.42, 0.75, 0.16), rear=[(0.08, 0.92, 0.12, 0.9, glass, False)], front=[(0.06, 0.94, 0.08, 0.92, glass, False)])
        elif v.kind == "auto":
            box(-l / 2 + 0.05, -l / 2 + 0.55, w / 2 - 0.02, 0.0, 0.5, dark)
            box(-l / 2, l / 2, w / 2, 0.22, 0.95, (62, 138, 52), (0.02, 0.45, 0.0), rear=tail(0.04, 0.17, 0.5, 0.78) + [(0.33, 0.67, 0.2, 0.42, (60, 200, 235), False)])
            box(-l / 2 + 0.03, l / 2 - 0.5, w / 2 - 0.02, 0.95, 1.72, (40, 196, 238), (0.12, 0.3, 0.12), rear=[(0.2, 0.8, 0.28, 0.72, dark, False)], front=[(0.08, 0.92, 0.05, 0.8, glass, False)])
        else:
            for x in (-2.4, 2.4):
                box(x - 0.5, x + 0.5, w / 2 - 0.03, 0.0, 1.0, dark)
            box(-l / 2, l / 2 - 1.7, w / 2, 0.75, 3.0, (44, 96, 176), rear=[(0.04, 0.96, 0.05, 0.95, (52, 170, 226), False), (0.1, 0.9, 0.12, 0.88, (50, 78, 150), False), (0.42, 0.58, 0.12, 0.88, (52, 170, 226), False)] + tail(0.04, 0.14, 0.02, 0.1))
            box(l / 2 - 1.6, l / 2, w / 2 - 0.05, 0.6, 2.6, (48, 150, 214), (0, 0.2, 0.05), front=lamps + [(0.08, 0.92, 0.55, 0.92, glass, False)])

        back = v.direction > 0
        if night or (braking and back):
            for side in (-1, 1):
                p = world3(np.array([[(-l / 2 - 0.05) if back else (l / 2 + 0.05), side * (w / 2 - 0.2), 0.72 if v.kind != "truck" else 0.9]]))[0]
                self._glow(*p, 0.55 if back else 1.6, (60, 50, 255) if back else (235, 245, 255), (0.8 if braking else 0.45) if back else 0.95)

    def _glow(self, X, Y, Z, size, colour, strength):
        u, v = ground_to_pixel(self.cam, X, Y, Z)
        if not np.isfinite(u):
            return
        r = int(np.clip(self.cam.focal * size / max(X - self.cam.forward, 1), 2, 160))
        x0, y0 = int(u) - r, int(v) - r
        a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x0 + 2 * r, self.cam.width), min(y0 + 2 * r, self.cam.height)
        if a1 <= a0 or b1 <= b0:
            return
        g = cv2.resize(self.blob, (2 * r, 2 * r))[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0, None] * strength
        view = self.img[b0:b1, a0:a1]
        view[:] = np.clip(view + g * np.float32(colour), 0, 255).astype(np.uint8)

    # ----------------------------------------------------------- the camera

    def _tip(self, angle):
        """Tip the camera forward by a small angle, because the car nods or the
        road climbs. The bonnet tips with it, so
        it is drawn afterwards."""
        if abs(angle) < 1e-5:
            return
        cam, c, s = self.cam, np.cos(angle), np.sin(angle)
        K = np.array([[cam.focal, 0, cam.width / 2], [0, cam.focal, cam.height / 2], [0, 0, 1]])
        H = K @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ np.linalg.inv(K)
        size = (cam.width, cam.height)
        self.img = cv2.warpPerspective(self.img, H, size, borderMode=cv2.BORDER_REPLICATE)
        self.mask = cv2.warpPerspective(self.mask, H, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    def _hood(self):
        """Our own bonnet along the bottom edge. The network must learn that it
        is not an obstacle, which is why comma10k has a class for it."""
        if self.hood <= 0:
            return
        W, H = self.cam.width, self.cam.height
        x = np.linspace(-0.05, 1.05, 40)
        y = H * (1 - self.hood * (1 - 0.35 * (2 * x - 1) ** 2))
        p = np.int32(np.concatenate([np.stack([x * W, y], 1), [[W * 1.05, H * 1.2], [-0.05 * W, H * 1.2]]]) * 16)
        cv2.fillPoly(self.img, [p], self._shade((74, 70, 66), 6, 0, self.world.s, 0.9), cv2.LINE_AA, 4)
        cv2.polylines(self.img, [p[:40]], False, self._shade((150, 146, 140), 6, 0, self.world.s, 0.9), 2, cv2.LINE_AA, 4)
        cv2.fillPoly(self.mask, [p], int(MY_CAR), cv2.LINE_8, 4)

    def _lens(self, world, dt):
        """Exposure that takes a moment to adapt, raindrops, and sensor noise."""
        wx, img, rng = world.weather, self.img, self.rng
        dark = any(a < world.s < b for a, b in wx.tunnels)
        want = 1.45 if dark else 1.0
        self.exposure += (want - self.exposure) * min(1, dt / 0.6)
        jump = self.exposure / want
        gain = self.exposure if not dark else self.exposure * np.clip(jump, 0.5, 1)
        if not dark and wx.tunnels:
            gain *= np.clip(jump, 1, 1.6)
        if wx.rain > 0:
            H, W = img.shape[:2]
            streaks = np.zeros((H, W), np.uint8)
            for _ in range(int(260 * wx.rain)):
                x, y, ln = rng.integers(W), rng.integers(H), rng.integers(8, 34) * H // 480
                cv2.line(streaks, (int(x), int(y)), (int(x + ln * 0.18), int(y + ln)), int(rng.integers(35, 95)), 1, cv2.LINE_AA)
            bright = 0.25 + 0.75 * self.day
            img = cv2.add(img, cv2.merge([cv2.convertScaleAbs(streaks, alpha=bright)] * 3))
            for x, y, r in self.drops[: int(60 * wx.rain)]:  # drops on the glass, slowly sliding
                cy = int(((y + world.t * 0.02 * r) % 1) * H)
                cx, rad = int(x * W), int(2 + 6 * r * H / 480)
                a0, b0, a1, b1 = max(cx - rad, 0), max(cy - rad, 0), min(cx + rad, W), min(cy + rad, H)
                if a1 - a0 > 2 and b1 - b0 > 2:
                    img[b0:b1, a0:a1] = cv2.blur(img[b0:b1, a0:a1], (2 * rad + 1, 2 * rad + 1))
        grain = np.empty(img.shape, np.int16)
        cv2.setRNGSeed(int(rng.integers(1 << 30)))
        cv2.randn(grain, 0, 2.0 + 5.0 * (1 - self.day) + 3 * dark)
        img = cv2.add(cv2.convertScaleAbs(img, alpha=float(gain)), grain, dtype=cv2.CV_8U)
        self.img = cv2.GaussianBlur(img, (3, 3), 0.55)
