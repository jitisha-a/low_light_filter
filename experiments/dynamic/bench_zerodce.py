#!/usr/bin/env python3
"""
Static-bag benchmark: Zero-DCE++ + classical pipeline.
Replaces the ROS node filter_classic_and_model.py for offline bag runs.

    python3 experiments/dynamic/bench_zerodce.py ~/bags/static_dark_01 --condition dark --id 23

Needs the same environment as the node (torch, vendored Zero-DCE++ in lowlight_aruco/)
plus ROS sourced so rosbag2_py can read the bag.  See bench_common.py for what is timed.
"""
import os
import sys

import cv2
import numpy as np
import torch

import bench_common as bc

ZERO_DCE_REPO_PATH = os.environ.get(
    "ZERO_DCE_REPO_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lowlight_aruco"),
)
ZERO_DCE_REPO_PATH = os.path.abspath(ZERO_DCE_REPO_PATH)
ZERO_DCE_WEIGHTS = os.path.join(ZERO_DCE_REPO_PATH, "weights", "Epoch99.pth")

if not os.path.exists(ZERO_DCE_REPO_PATH):
    raise FileNotFoundError(f"Zero-DCE++ folder not found at: {ZERO_DCE_REPO_PATH}")
if not os.path.exists(ZERO_DCE_WEIGHTS):
    raise FileNotFoundError(f"Zero-DCE++ weights not found at: {ZERO_DCE_WEIGHTS}")

sys.path.append(ZERO_DCE_REPO_PATH)
from zerodce_net import enhance_net_nopool  # noqa: E402  (vendored Zero-DCE++, see third_party/ATTRIBUTION.md)

SCALE_FACTOR = 12  # fixed by the Epoch99.pth checkpoint - do not change


def pick_device(arg):
    if arg == 'cpu':
        return torch.device('cpu')
    if arg == 'cuda':
        if not torch.cuda.is_available():
            sys.exit('--device cuda requested but CUDA is not available')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ZeroDCEStage(bc.ModelStage):
    name = 'zerodce++'

    def __init__(self, device_arg, threads):
        if threads > 0:
            torch.set_num_threads(threads)
        self.dev = pick_device(device_arg)
        self.device = self.dev.type
        self.extra = 'torch_threads=%d' % torch.get_num_threads()
        model = enhance_net_nopool(SCALE_FACTOR).to(self.dev)
        model.load_state_dict(torch.load(ZERO_DCE_WEIGHTS, map_location=self.dev))
        model.eval()
        self.model = model

    def sync(self):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize()

    def pre(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h = (rgb.shape[0] // SCALE_FACTOR) * SCALE_FACTOR
        w = (rgb.shape[1] // SCALE_FACTOR) * SCALE_FACTOR
        rgb = rgb[0:h, 0:w, :]
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.dev)

    def infer(self, tensor):
        with torch.no_grad():
            enhanced, _params_maps = self.model(tensor)
        return enhanced

    def post(self, enhanced):
        out = enhanced.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
        out = (out * 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


if __name__ == '__main__':
    bc.main(lambda dev, th: ZeroDCEStage(dev, th),
            'Static-bag benchmark: Zero-DCE++ + classical', default_device='auto')
