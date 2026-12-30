from pathlib import Path

import numpy as np
import pytest

WEIGHTS = Path(__file__).parents[1] / "weights" / "road-seg-s.onnx"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="no weights in this checkout")
def test_frame_in_mask_out():
    from pilot.segment import Segmenter

    eyes = Segmenter(WEIGHTS)
    mask = eyes(np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8))
    assert mask.shape == (eyes.height, eyes.width)
    assert mask.dtype == np.uint8 and mask.max() <= 4


@pytest.mark.skipif(not WEIGHTS.exists(), reason="no weights in this checkout")
def test_sees_a_simulated_road():
    """Mostly right on a fresh scene, so a broken export cannot slip through."""
    import cv2

    from pilot.config import Camera
    from pilot.segment import Segmenter
    from sim.drive import SCENES, build
    from sim.render import Renderer

    eyes = Segmenter(WEIGHTS)
    frame, truth = Renderer(Camera(pitch=0.03).resized(640, 480), 11).render(build(SCENES["day"], 11))
    mask = eyes(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    truth = cv2.resize(truth, eyes.size, interpolation=cv2.INTER_NEAREST)
    assert (mask == truth).mean() > 0.93
