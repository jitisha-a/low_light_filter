"""Learned enhancement stage: Zero-DCE++ (report Algorithm 2).

Same pre/post-processing as ZeroDCEStage in experiments/static/bench_zerodce.py.
"""
import os

import cv2
import numpy as np
import torch

from .zerodce_net import enhance_net_nopool

SCALE_FACTOR = 12  # fixed by the Epoch99.pth checkpoint - do not change
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'Epoch99.pth')


def pick_device(name='auto'):
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


class ZeroDCE:
    """Loads the model once. Calling it on a BGR frame returns the enhanced frame as 8-bit greyscale.

    The output is cropped to a multiple of SCALE_FACTOR, so it can be a few pixels smaller than the input.
    """

    def __init__(self, device='auto', weights=DEFAULT_WEIGHTS):
        self.device = pick_device(device)
        self.model = enhance_net_nopool(SCALE_FACTOR).to(self.device)
        self.model.load_state_dict(torch.load(weights, map_location=self.device))
        self.model.eval()

    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h = (rgb.shape[0] // SCALE_FACTOR) * SCALE_FACTOR
        w = (rgb.shape[1] // SCALE_FACTOR) * SCALE_FACTOR
        x = torch.from_numpy(rgb[0:h, 0:w, :]).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            enhanced, _ = self.model(x)
        out = enhanced.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
        out = (out * 255.0).astype(np.uint8)
        return cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)
