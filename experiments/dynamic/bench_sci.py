#!/usr/bin/env python3
"""
Static-bag benchmark: SCI + classical pipeline.
Replaces the ROS node sci_&_classic_filter.py for offline bag runs.

    python3 experiments/dynamic/bench_sci.py ~/bags/static_dark_01 --condition dark --id 23

Defaults to CPU (as in the node, matching the Pi 4 target); use --device cuda to compare.
Needs torch, vendored third_party/sci and ROS sourced (rosbag2_py).
See bench_common.py for what is timed.
"""
import os
import sys

import cv2
import numpy as np
import torch

import bench_common as bc

SCI_REPO_PATH = os.environ.get(
    "SCI_REPO_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "sci"),
)
SCI_REPO_PATH = os.path.abspath(SCI_REPO_PATH)
SCI_WEIGHTS = os.path.join(SCI_REPO_PATH, "weights", "difficult.pt")  # trained on DarkFace

if not os.path.exists(SCI_REPO_PATH):
    raise FileNotFoundError(f"SCI folder not found at: {SCI_REPO_PATH}")
if not os.path.exists(SCI_WEIGHTS):
    raise FileNotFoundError(f"SCI weights not found at: {SCI_WEIGHTS}")

sys.path.append(SCI_REPO_PATH)
from model import Finetunemodel  # noqa: E402  (vendored)


def pick_device(arg):
    if arg == 'cuda':
        if not torch.cuda.is_available():
            sys.exit('--device cuda requested but CUDA is not available')
        return torch.device('cuda')
    return torch.device('cpu')   # 'auto' and 'cpu' -> CPU, like the node


class SCIStage(bc.ModelStage):
    name = 'sci'

    def __init__(self, device_arg, threads):
        if threads > 0:
            torch.set_num_threads(threads)
        self.dev = pick_device(device_arg)
        self.device = self.dev.type
        self.extra = 'torch_threads=%d' % torch.get_num_threads()

        # Finetunemodel calls torch.load without map_location; force CPU mapping while
        # constructing it (same workaround as the node), then restore.
        original_torch_load = torch.load

        def _cpu_only_load(*args, **kwargs):
            kwargs.setdefault('map_location', 'cpu')
            return original_torch_load(*args, **kwargs)

        torch.load = _cpu_only_load
        try:
            model = Finetunemodel(SCI_WEIGHTS)
        finally:
            torch.load = original_torch_load
        self.model = model.to(self.dev)
        self.model.eval()

    def sync(self):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize()

    def pre(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.dev)

    def infer(self, tensor):
        with torch.no_grad():
            _illumination, enhanced = self.model(tensor)
        return enhanced

    def post(self, enhanced):
        out = enhanced.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
        out = (out * 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


if __name__ == '__main__':
    bc.main(lambda dev, th: SCIStage(dev, th),
            'Static-bag benchmark: SCI + classical', default_device='cpu')
