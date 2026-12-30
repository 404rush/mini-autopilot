import numpy as np

from pilot.config import Camera
from pilot.ground import BirdsEye, aim_from_vanishing_point, ground_to_pixel, horizon_row, pixel_to_ground

CAM = Camera(pitch=0.05, yaw=-0.02)


def test_there_and_back():
    X, Y = np.meshgrid(np.linspace(5, 60, 12), np.linspace(-6, 6, 9))
    x2, y2 = pixel_to_ground(CAM, *ground_to_pixel(CAM, X, Y))
    assert np.allclose(X, x2, atol=1e-6) and np.allclose(Y, y2, atol=1e-6)


def test_by_hand():
    # A level camera 1.22 m up. A point 20 m ahead of the lens sits
    # 910 * 1.22 / 20 = 55.5 pixels below the middle of the picture.
    level = Camera()
    u, v = ground_to_pixel(level, 20 + level.forward, 0.0)
    assert abs(u - 582) < 1e-6 and abs(v - (437 + 55.51)) < 0.01
    # and a point to the left lands left of the middle
    assert ground_to_pixel(level, 20, 2.0)[0] < 582


def test_sky_is_not_road():
    X, _ = pixel_to_ground(CAM, 500.0, horizon_row(CAM) - 5)
    assert np.isnan(X)


def test_vanishing_point_gives_the_tilt_back():
    u, v = ground_to_pixel(CAM, 1e7, 0.0)
    found = aim_from_vanishing_point(Camera(), u, v)
    assert abs(found.pitch - CAM.pitch) < 1e-4 and abs(found.yaw - CAM.yaw) < 1e-4


def test_resizing_the_picture_changes_nothing_on_the_road():
    small = CAM.resized(384, int(384 * 874 / 1164))
    X, Y = pixel_to_ground(CAM, 700.0, 600.0)
    k = 384 / 1164
    X2, Y2 = pixel_to_ground(small, 700.0 * k, small.height / 2 + (600.0 - 437) * k)
    assert abs(X - X2) < 0.02 and abs(Y - Y2) < 0.01


def test_birds_eye_is_in_metres():
    view = BirdsEye(CAM, (4, 44), 8, (320, 480))
    u, v = ground_to_pixel(CAM, 24.0, 4.0)
    p = view.H @ np.array([u, v, 1.0])
    assert np.allclose(p[:2] / p[2], view.to_map(24.0, 4.0), atol=0.5)
