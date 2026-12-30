"""Turn a trained checkpoint into one .onnx file that runs anywhere.

    python -m train.export runs/first/best.pt weights/road-seg-s.onnx

The exported file is checked against PyTorch before it is accepted.
"""
import argparse
from pathlib import Path

import onnxruntime as ort
import torch

from train.model import ForExport, UNet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path, nargs="?", default=Path("weights/road-seg-s.onnx"))
    args = ap.parse_args()

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = UNet(saved["encoder"], pretrained=False)
    net.load_state_dict(saved["net"])
    model = ForExport(net).eval()
    w, h = saved["size"]
    frame = torch.randint(0, 256, (1, h, w, 3), dtype=torch.uint8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (frame,), str(args.out), input_names=["frames"], output_names=["mask"],
                      opset_version=17, dynamo=False, do_constant_folding=True)

    with torch.no_grad():
        ours = model(frame).numpy()
    theirs = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"]).run(None, {"frames": frame.numpy()})[0]
    agree = (ours == theirs).mean()
    assert agree > 0.999, f"only {agree:.4f} of the pixels agree with PyTorch"
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB, {w}x{h}, {100 * agree:.2f}% of pixels agree with PyTorch")


if __name__ == "__main__":
    main()
