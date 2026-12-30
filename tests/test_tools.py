"""The small helpers around the pilot."""
import cv2
import numpy as np
import pytest

from pilot.config import Camera
from pilot.ground import ground_to_pixel
from pilot.measure import describe
from pilot.video import VideoFile, open_video
from train.get_comma10k import COLOURS, colour_to_class
from train.own_frames import finish


def test_colours_and_classes_match():
    classes = np.random.default_rng(0).integers(0, 5, (20, 30))
    assert np.array_equal(colour_to_class(COLOURS[classes].astype(np.uint8)), classes)


def test_corrected_masks_become_training_data(tmp_path):
    (tmp_path / "paint").mkdir()
    (tmp_path / "mask").mkdir()
    classes = np.random.default_rng(1).integers(0, 5, (40, 60))
    cv2.imwrite(str(tmp_path / "paint" / "a_0.png"), COLOURS[classes][..., ::-1].astype(np.uint8))
    finish(tmp_path)
    assert np.array_equal(cv2.imread(str(tmp_path / "mask" / "a_0.png"), cv2.IMREAD_GRAYSCALE), classes)


def test_measuring_a_known_spot():
    cam = Camera(pitch=0.06, yaw=0.01)
    u, v = ground_to_pixel(cam, 20.0 + cam.forward, -1.5)
    assert describe(cam, u, v) == "20.0 m ahead of the lens, 1.5 m to the right"


def test_video_problems_are_said_out_loud(tmp_path):
    with pytest.raises(SystemExit, match="cannot open"):
        open_video(tmp_path / "typo.mp4")
    with pytest.raises(SystemExit, match=".mp4"):
        VideoFile(tmp_path / "folder", 20)


def test_writes_into_a_new_folder(tmp_path):
    out = VideoFile(tmp_path / "new" / "clip.mp4", 20)
    for _ in range(5):
        out.write(np.zeros((120, 160, 3), np.uint8))
    out.close()
    assert open_video(tmp_path / "new" / "clip.mp4") == (160, 120, 20.0, 5)
