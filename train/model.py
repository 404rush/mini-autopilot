"""The segmentation network: a small U-Net on a pretrained encoder.

The encoder (from timm) shrinks the image five times and learns what things
are. The decoder below grows it back and learns where they are. Skip
connections hand the decoder the sharp early features, which is how two-pixel
wide lane lines survive.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class Up(nn.Module):
    """Double the size, add the matching encoder features, mix with one conv."""

    def __init__(self, deep, skip, out):
        super().__init__()
        self.squeeze = nn.Conv2d(deep, out, 1, bias=False)
        self.skip = nn.Conv2d(skip, out, 1, bias=False)
        self.mix = nn.Sequential(
            nn.BatchNorm2d(out), nn.ReLU(inplace=True),
            nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True),
        )

    def forward(self, deep, skip):
        deep = F.interpolate(self.squeeze(deep), size=skip.shape[-2:], mode="nearest")
        return self.mix(deep + self.skip(skip))


class UNet(nn.Module):
    def __init__(self, encoder="mobilenetv3_large_100", classes=5, widths=(96, 64, 48, 32), pretrained=True,
                 encoder_file=None):
        super().__init__()
        # encoder_file lets the ImageNet weights come from a local file when
        # the Hugging Face hub is not reachable.
        extra = {"pretrained_cfg_overlay": {"file": encoder_file}} if encoder_file else {}
        self.encoder = timm.create_model(encoder, features_only=True, pretrained=pretrained, **extra)
        channels = self.encoder.feature_info.channels()  # one entry per stride 2, 4, 8, 16, 32
        deep, ups = channels[-1], []
        for skip, out in zip(reversed(channels[:-1]), widths):
            ups.append(Up(deep, skip, out))
            deep = out
        self.ups = nn.ModuleList(ups)
        self.head = nn.Conv2d(deep, classes, 1)

    def forward(self, x):
        """x: (N, 3, H, W), normalised. Returns logits (N, classes, H, W)."""
        features = self.encoder(x)
        y = features[-1]
        for up, skip in zip(self.ups, reversed(features[:-1])):
            y = up(y, skip)
        return F.interpolate(self.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)


class ForExport(nn.Module):
    """What gets shipped: uint8 RGB frames in, class numbers out.

    Normalising and argmax live inside the file, so nobody who loads the ONNX
    model has to remember the ImageNet mean or which axis the classes are on.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, frames):  # (N, H, W, 3) uint8
        x = (frames.permute(0, 3, 1, 2).float() - self.mean) / self.std
        # Shape here is (N, 5, H, W). Axis 0 is the batch and axis 1 holds the
        # classes, so argmax(0) on a batch would compare photos, not classes.
        return self.net(x).argmax(1).to(torch.uint8)
