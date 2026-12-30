"""Things in front of the car, drawn as flat shapes at a known distance."""
import cv2
import numpy as np
import pytest

from pilot.config import MOVABLE, ROAD, UNDRIVABLE, Camera
from pilot.ground import ground_to_pixel, horizon_row
from pilot.lanes import Lane
from pilot.lead import LeadTracker

CAM = Camera(pitch=0.03).resized(384, 288)
LANE = Lane(0, 0, 0, 3.5, 0.1, 15.0, True, True)

# Each shape is a list of boxes: left, right, bottom, top, in metres.
SHAPES = {
    "car": [(0.86, 0.66, 0, 0.6), (-0.66, -0.86, 0, 0.6), (0.86, -0.86, 0.25, 1.44)],  # two tyres and a body above them
    "scooter": [(0.07, -0.07, 0, 0.5), (0.33, -0.33, 0.22, 1.0), (0.25, -0.25, 0.9, 1.65)],
    "person": [(0.22, -0.22, 0, 0.9), (0.25, -0.25, 0.8, 1.7)],
}


def picture(shape, gap, shift=0.0):
    mask = np.full((288, 384), UNDRIVABLE, np.uint8)
    mask[int(horizon_row(CAM)) + 1 :] = ROAD
    for left, right, low, high in SHAPES[shape]:
        across = np.array([left, right, right, left]) + shift
        u, v = ground_to_pixel(CAM, np.full(4, gap + 3.6), across, np.array([low, low, high, high]))
        cv2.fillConvexPoly(mask, np.int32(np.stack([u, v], 1) * 16), MOVABLE, cv2.LINE_8, 4)
    return mask


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("gap", [5, 12, 20])
def test_sees_it_at_the_right_distance(shape, gap):
    found = LeadTracker(CAM).look(picture(shape, gap), LANE)
    assert found is not None
    assert abs(found - gap) < 0.12 * (gap + 3.6)


def test_ignores_the_next_lane():
    assert LeadTracker(CAM).look(picture("car", 15, shift=3.5), LANE) is None


def test_empty_road():
    empty = np.full((288, 384), ROAD, np.uint8)
    assert LeadTracker(CAM).look(empty, LANE) is None
    assert LeadTracker(CAM).update(empty, LANE, 10.0, 0.05) is None


def test_measures_how_fast_it_closes():
    tracker, gap = LeadTracker(CAM), 25.0
    for _ in range(60):  # three seconds, coming closer at 3 m/s
        gap -= 3.0 * 0.05
        lead = tracker.update(picture("car", gap), LANE, 10.0, 0.05)
    assert abs(lead.gap - gap) < 2.0
    assert abs(lead.speed - 7.0) < 2.0


def test_reacts_when_someone_steps_out():
    tracker = LeadTracker(CAM)
    for _ in range(20):
        tracker.update(picture("car", 40), LANE, 10.0, 0.05)
    for _ in range(4):  # a fifth of a second
        lead = tracker.update(picture("person", 10), LANE, 10.0, 0.05)
    assert abs(lead.gap - 10) < 2


def test_one_bad_frame_changes_nothing():
    tracker = LeadTracker(CAM)
    for _ in range(20):
        tracker.update(picture("car", 20), LANE, 10.0, 0.05)
    assert abs(tracker.update(picture("person", 6), LANE, 10.0, 0.05).gap - 20) < 2.5


def test_a_wild_reading_does_not_turn_the_car_around():
    """Far away one row of pixels is many metres, so readings jump. Whatever
    they do, a car in our lane never seems to drive towards us."""
    tracker = LeadTracker(CAM)
    for gap in [82, 82, 82, 68, 58, 50, 44, 40, 40, 40]:
        lead = tracker.update(picture("car", gap), LANE, 18.0, 0.05)
    assert lead.speed >= 0 and tracker.x[1] >= -18.0
