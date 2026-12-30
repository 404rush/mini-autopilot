"""Runs the segmentation network. Needs onnxruntime only, not PyTorch."""
import onnxruntime as ort

from pilot.config import fit


class Segmenter:
    """frame (H, W, 3) uint8 RGB  ->  mask (h, w) uint8 with classes 0..4

    The .onnx file expects a batch of raw frames and does the normalising and
    the argmax itself. The mask comes back at the network's own size, because
    ground.py can work at any size and scaling up would only invent pixels.
    """

    def __init__(self, path="weights/road-seg-s.onnx", threads=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        usable = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.net = ort.InferenceSession(str(path), options, providers=usable)
        self.input = self.net.get_inputs()[0].name
        _, self.height, self.width, _ = self.net.get_inputs()[0].shape

    @property
    def size(self):
        return self.width, self.height

    def __call__(self, frame):
        # [None] adds the batch axis: (H, W, 3) -> (1, H, W, 3).
        return self.net.run(["mask"], {self.input: fit(frame, self.size)[None]})[0][0]


class Recorded:
    """Plays back masks that were already computed, in order, so that a video
    can be calibrated first and driven second without running the network twice."""

    def __init__(self, masks):
        self.masks, self.next = masks, 0
        self.size = masks[0].shape[1], masks[0].shape[0]

    def __call__(self, frame):
        self.next += 1
        return self.masks[self.next - 1]
