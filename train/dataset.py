"""Image + mask pairs, with the augmentation that makes a small dataset go further."""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from train.files import IGNORE

cv2.setNumThreads(0)  # the DataLoader already runs several workers
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def random_view(img, mask, size, rng):
    """Random zoom, position and small roll, as if the camera were a different one."""
    h, w = mask.shape
    out_w, out_h = size
    zoom = np.exp(rng.uniform(np.log(0.75), np.log(1.9)))  # below 1 leaves a border, which is ignored
    scale = zoom * max(out_w / w, out_h / h)
    angle = np.radians(rng.normal(0, 1.5))
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    # Aim the crop near the horizon, where the far road is.
    cx = w * (0.5 + rng.uniform(-0.5, 0.5) * max(0, 1 - 1 / zoom))
    cy = h * (0.52 + rng.uniform(-0.45, 0.45) * max(0, 1 - 1 / zoom))
    M = np.array([[c, -s, out_w / 2 - c * cx + s * cy], [s, c, out_h / 2 - s * cx - c * cy]], np.float32)
    if rng.random() < 0.5:  # mirror: right-hand traffic becomes left-hand traffic
        M[0] = -M[0]
        M[0, 2] += out_w - 1
    interp = cv2.INTER_AREA if scale < 0.6 else cv2.INTER_LINEAR
    img = cv2.warpAffine(img, M, size, flags=interp, borderValue=(0, 0, 0))
    mask = cv2.warpAffine(mask, M, size, flags=cv2.INTER_NEAREST, borderValue=IGNORE)
    return img, mask


def random_light(img, rng):
    """Exposure, contrast, colour cast, blur and noise: cheap night, haze and rain."""
    x = np.arange(256, dtype=np.float32) / 255
    gamma = np.exp(rng.normal(0, 0.35))
    gain, lift = np.exp(rng.normal(0, 0.2)), rng.normal(0, 0.05)
    cast = np.exp(rng.normal(0, 0.05, 3))
    lut = np.clip((x[:, None] ** gamma * gain + lift) * cast, 0, 1) * 255
    img = cv2.LUT(img, lut.astype(np.uint8).reshape(256, 1, 3))
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.3:
        noise = np.empty(img.shape, np.int16)
        cv2.setRNGSeed(int(rng.integers(1 << 30)))
        cv2.randn(noise, 0, float(rng.uniform(3, 14)))
        img = cv2.add(img, noise, dtype=cv2.CV_8U)
    return img


class RoadScenes(Dataset):
    def __init__(self, pairs, size=(384, 288), augment=False, seed=0):
        self.pairs, self.size, self.augment, self.seed, self.epoch = pairs, size, augment, seed, 0

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_path, mask_path = self.pairs[i]
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if self.augment:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            img, mask = random_view(img, mask, self.size, rng)
            img = random_light(img, rng)
        else:
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)
        x = (img.astype(np.float32) - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(mask.astype(np.int64))
