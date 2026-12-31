"""Every number that describes a camera, a car or a limit lives here.

Axes, used everywhere in this project:
    X  metres forward from the rear axle
    Y  metres to the left
    u, v  pixel column and row
Angles are radians. Turning left is positive.
"""
from dataclasses import dataclass, field, replace
from math import radians, tan

import cv2

CLASSES = ("road", "lane", "undrivable", "movable", "my_car")
ROAD, LANE, UNDRIVABLE, MOVABLE, MY_CAR = range(5)


@dataclass(frozen=True)
class Camera:
    """A pinhole camera behind the windscreen. Defaults match comma.ai's EON,
    the device that recorded comma10k and comma2k19."""

    width: int = 1164
    height: int = 874
    focal: float = 910.0  # in pixels, at the width above
    mount_height: float = 1.22  # lens above the road, metres
    pitch: float = 0.0  # positive = looking down
    yaw: float = 0.0  # positive = looking left
    forward: float = 1.5  # lens ahead of the rear axle, metres

    def resized(self, width, height):
        """The same camera after `fit` has cropped and scaled its picture."""
        scale = max(width / self.width, height / self.height)
        return replace(self, width=width, height=height, focal=self.focal * scale)


def focal_length(width, field_of_view):
    """In pixels, for a picture `width` pixels wide that shows this many degrees
    from its left edge to its right edge."""
    return width / 2 / tan(radians(field_of_view) / 2)


def crop_box(w, h, size):
    """The largest centred box with the shape of `size`: x, y, width, height."""
    if abs(w * size[1] / (h * size[0]) - 1) < 0.01:
        return 0, 0, w, h  # already the right shape, give or take a row
    scale = max(size[0] / w, size[1] / h)
    cw, ch = min(w, round(size[0] / scale)), min(h, round(size[1] / scale))
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def fit(picture, size, labels=False):
    """Cut the middle out of a picture so that it has the right shape, then
    scale it. Squeezing a 16:9 video into a 4:3 network instead would stretch
    the road upwards and make every distance wrong. Masks need labels=True,
    since halfway between class 1 and class 3 is not class 2."""
    h, w = picture.shape[:2]
    if (w, h) == tuple(size):
        return picture
    x, y, cw, ch = crop_box(w, h, size)
    how = cv2.INTER_NEAREST if labels else cv2.INTER_AREA if cw > size[0] else cv2.INTER_LINEAR
    return cv2.resize(picture[y : y + ch, x : x + cw], tuple(size), interpolation=how)


@dataclass(frozen=True)
class Car:
    wheelbase: float = 2.65
    steer_ratio: float = 16.0  # steering wheel degrees per road wheel degree
    understeer: float = 0.0010  # extra steering needed as speed rises, s^2/m^2
    max_steer: float = 0.55  # road wheel angle, radians
    nose: float = 3.6  # rear axle to front bumper, metres
    tail: float = 0.9  # rear axle to rear bumper
    width: float = 1.75
    dive: float = 0.0047  # how far the nose dips when braking, radians per m/s^2 (0.27 degrees)


@dataclass(frozen=True)
class Limits:
    """Hard caps applied after the controller, whatever it asks for.

    3 m/s^2 and 5 m/s^3 are the lateral caps openpilot uses."""

    lateral_accel: float = 3.0
    lateral_jerk: float = 5.0
    accel: float = 1.5
    # How hard it may brake depends on the braking it would take to stay clear.
    brake: float = 3.0  # normally
    firm_brake: float = 5.0  # once it would take firm_from
    firm_from: float = 1.5
    emergency_brake: float = 8.0  # once it would take emergency_from. About what tyres can do on a dry road
    emergency_from: float = 3.0


@dataclass(frozen=True)
class Config:
    camera: Camera = field(default_factory=Camera)
    car: Car = field(default_factory=Car)
    limits: Limits = field(default_factory=Limits)
    set_speed: float = 15.0  # m/s
    comfort_lateral_accel: float = 1.6  # slows down for bends beyond this
    lane_width: float = 3.5  # first guess, then measured
    keep_left: bool = True  # India, UK, Japan. Set to False for right-hand traffic
    preview_time: float = 1.5  # how many seconds ahead the steering aims
    time_gap: float = 1.6  # seconds kept behind the car in front
    standstill_gap: float = 5.0  # metres
    lost_after: float = 1.0  # seconds of blurry lanes before asking for a human
