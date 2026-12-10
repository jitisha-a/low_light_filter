#!/usr/bin/env python3
"""
Static-bag benchmark: MobileIE + classical pipeline.
Replaces the ROS node mobileie_&_classic_filter.py for offline bag runs.

    python3 experiments/dynamic/bench_mobileie.py ~/bags/static_dark_01 --condition dark --id 23
    python3 experiments/dynamic/bench_mobileie.py ~/bags/static_dark_01 --condition dark --device cpu

Needs torch, vendored third_party/mobileie and ROS sourced (rosbag2_py).
See bench_common.py for what is timed.
"""
import os
import sys

import cv2
import numpy as np
import torch

import bench_common as bc

MOBILEIE_REPO_PATH = os.environ.get(
    "MOBILEIE_REPO_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "mobileie"),
)
MOBILEIE_REPO_PATH = os.path.abspath(MOBILEIE_REPO_PATH)
MOBILEIE_WEIGHTS_NAME = "lolv2_real_best_slim.pkl"   # or lolv1_best_slim.pkl
MOBILEIE_WEIGHTS = os.path.join(MOBILEIE_REPO_PATH, "weights", MOBILEIE_WEIGHTS_NAME)
MOBILEIE_CHANNELS = 12  # fixed by the pretrained checkpoints

if not os.path.exists(MOBILEIE_REPO_PATH):
    raise FileNotFoundError(f"MobileIE folder not found at: {MOBILEIE_REPO_PATH}")
if not os.path.exists(MOBILEIE_WEIGHTS):
    raise FileNotFoundError(f"MobileIE weights not found at: {MOBILEIE_WEIGHTS}")

sys.path.append(MOBILEIE_REPO_PATH)
from mobileie_model import MobileIELLENetS  # noqa: E402  (vendored)


def pick_device(arg):
    if arg == 'cpu':
        return torch.device('cpu')
    if arg == 'cuda':
        if not torch.cuda.is_available():
            sys.exit('--device cuda requested but CUDA is not available')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class MobileIEStage(bc.ModelStage):
    name = 'mobileie'

    def __init__(self, device_arg, threads):
        if threads > 0:
            torch.set_num_threads(threads)
        self.dev = pick_device(device_arg)
        self.device = self.dev.type
        self.extra = 'torch_threads=%d;weights=%s' % (torch.get_num_threads(), MOBILEIE_WEIGHTS_NAME)
        if self.dev.type == 'cuda':
            torch.backends.cudnn.benchmark = True   # as in the node; warm-up frames absorb the tuning
        model = MobileIELLENetS(channels=MOBILEIE_CHANNELS)
        state_dict = torch.load(MOBILEIE_WEIGHTS, map_location='cpu')
        model.load_state_dict(state_dict, strict=True)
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
            enhanced = self.model(tensor)   # output IS the enhanced image
        return enhanced

    def post(self, enhanced):
        out = enhanced.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
        out = (out * 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


if __name__ == '__main__':
    bc.main(lambda dev, th: MobileIEStage(dev, th),
            'Static-bag benchmark: MobileIE + classical', default_device='auto')
