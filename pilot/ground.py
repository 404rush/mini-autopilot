"""From pixels to metres and back, assuming the road is flat.

A mask says "this pixel is lane paint". Steering needs "that paint is 14 m
ahead and 1.8 m to the left". If the road is flat, every pixel below the
horizon looks at exactly one spot on it, and the camera's height, pitch and
focal length are enough to work out which.

The flat road is an assumption, and it breaks on hills and speed bumps. An
error of 0.3 degrees in pitch moves a point 40 m away by about 7 m.
"""
from dataclasses import replace

import cv2
import numpy as np


def _axes(cam):
    """The camera's forward, right and down directions in car axes (X, Y, up)."""
    cp, sp, cy, sy = np.cos(cam.pitch), np.sin(cam.pitch), np.cos(cam.yaw), np.sin(cam.yaw)
    fwd = np.array([cp * cy, cp * sy, -sp])
    right = np.array([sy, -cy, 0.0])
    down = np.array([-sp * cy, -sp * sy, -cp])
    return fwd, right, down


def pixel_to_ground(cam, u, v):
    """Pixels to road metres. Pixels at or above the horizon come back as nan."""
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    r, d = (u - cam.width / 2) / cam.focal, (v - cam.height / 2) / cam.focal
    fwd, right, down = _axes(cam)
    ray = [fwd[i] + r * right[i] + d * down[i] for i in range(3)]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ray[2] < -1e-6, cam.mount_height / -ray[2], np.nan)
    return t * ray[0] + cam.forward, t * ray[1]


def ground_to_pixel(cam, X, Y, Z=0.0):
    """Car-frame metres to pixels. Points behind the lens come back as nan."""
    p = np.stack(np.broadcast_arrays(np.asarray(X, np.float64) - cam.forward, Y, np.asarray(Z, np.float64) - cam.mount_height))
    fwd, right, down = _axes(cam)
    depth, r, d = (np.tensordot(a, p, 1) for a in (fwd, right, down))
    depth = np.where(depth > 0.1, depth, np.nan)
    return cam.width / 2 + cam.focal * r / depth, cam.height / 2 + cam.focal * d / depth


def horizon_row(cam):
    return cam.height / 2 - cam.focal * np.tan(cam.pitch)


def aim_from_vanishing_point(cam, u, v):
    """The point where straight lane lines meet is the direction the car is
    heading, so its pixel gives away how the camera is tilted."""
    pitch = np.arctan((cam.height / 2 - v) / cam.focal)
    yaw = np.arctan((u - cam.width / 2) / cam.focal * np.cos(pitch))
    return replace(cam, pitch=float(pitch), yaw=float(yaw))


class BirdsEye:
    """Warp the camera picture into a top-down map of the road ahead."""

    def __init__(self, cam, x_range=(4.0, 44.0), y_half=8.0, size=(320, 480)):
        self.x_range, self.y_half, self.size = x_range, y_half, size
        X = np.array([x_range[0], x_range[0], x_range[1], x_range[1]])
        Y = np.array([y_half, -y_half, y_half, -y_half])
        src = np.stack(ground_to_pixel(cam, X, Y), 1).astype(np.float32)
        self.H = cv2.getPerspectiveTransform(src, np.stack(self.to_map(X, Y), 1).astype(np.float32))

    def to_map(self, X, Y):
        w, h = self.size
        near, far = self.x_range
        col = (self.y_half - np.asarray(Y)) / (2 * self.y_half) * w
        row = (far - np.asarray(X)) / (far - near) * h
        return col, row

    def warp(self, img, **kw):
        return cv2.warpPerspective(img, self.H, self.size, **kw)
