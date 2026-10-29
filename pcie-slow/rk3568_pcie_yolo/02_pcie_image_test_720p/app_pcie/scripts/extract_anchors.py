"""
Extract YOLOv5 anchors (raw and stride-scaled) from a .pt checkpoint.

Usage:
  python extract_anchors.py /path/to/best.pt
"""

import sys
from pathlib import Path

import torch


def main():
  if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)

  weights = Path(sys.argv[1])
  if not weights.is_file():
    sys.exit(f"File not found: {weights}")

  ckpt = torch.load(weights, map_location="cpu", weights_only=False)
  model = ckpt.get("model", ckpt.get("ema"))
  if model is None:
    sys.exit("No model or ema in checkpoint")

  anchors, stride = None, None
  # Find the first module with anchors attribute (Detect head)
  for m in model.model[::-1]:
    if hasattr(m, "anchors"):
      anchors = m.anchors.cpu()
      stride = m.stride.cpu()
      break

  if anchors is None:
    sys.exit("Anchors not found in model")

  print("anchors (normalized):")
  print(anchors)
  print("\nstride:")
  print(stride)
  print("\nanchors * stride:")
  scaled = anchors * stride.view(-1, 1, 1)
  print(scaled)
  print("\nflat list (anchors * stride):")
  print([round(float(x), 5) for x in scaled.reshape(-1).tolist()])


if __name__ == "__main__":
  main()
