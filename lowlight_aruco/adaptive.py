"""Adaptive pipeline (report Algorithm 3). No ROS needed.

Same logic as process_rows() in experiments/dynamic/bench_adaptive.py:
  1. Brightness gate: mean grey level of the raw frame, averaged over the last N frames.
     Below threshold -> heavy path; back to light only above threshold + hysteresis.
  2. Otherwise the light path runs. If target_id is not found, the heavy path is run on the
     same frame and its result is used (fallback).

  light path:  grey -> stretch -> CLAHE -> unsharp -> detect                   (no model, no NLM)
  heavy path:  Zero-DCE++ -> stretch -> NLM -> CLAHE -> unsharp -> detect
"""
import collections
import os
from dataclasses import dataclass

import cv2
import numpy as np
import yaml

from .classical import ArucoDetector, classical_stage, id_list

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


class Gate:
    """Brightness gate: heavy when smoothed mean < thresh, light again above thresh + hyst."""

    def __init__(self, thresh, hyst, smooth):
        self.thresh, self.hyst = thresh, hyst
        self.buf = collections.deque(maxlen=max(1, smooth))
        self.heavy = False

    def update(self, mean_value):
        self.buf.append(mean_value)
        sm = sum(self.buf) / len(self.buf)
        if self.heavy:
            if sm > self.thresh + self.hyst:
                self.heavy = False
        else:
            if sm < self.thresh:
                self.heavy = True
        return sm, self.heavy


@dataclass
class Result:
    enhanced: np.ndarray   # 8-bit greyscale image the detector ran on
    corners: tuple         # as returned by cv2.aruco
    ids: list              # detected marker IDs (empty list if none)
    path: str              # 'light', 'heavy' (sent by the gate) or 'fallback' (light missed, heavy rerun)
    brightness: float      # smoothed mean grey level used by the gate

    @property
    def found(self):
        return len(self.ids) > 0


class AdaptivePipeline:
    """Takes BGR frames, returns a Result. Keep one instance per camera stream (the gate has state)."""

    def __init__(self, config=None, device=None):
        cfg = config if isinstance(config, dict) else load_config(config or DEFAULT_CONFIG)
        self.cfg = cfg
        self.target_id = int(cfg['target_id'])
        self.fallback = bool(cfg.get('fallback', True))
        g = cfg['gate']
        self.gate = Gate(float(g['threshold']), float(g['hysteresis']), int(g['smooth_frames']))
        self.detector = ArucoDetector(cfg['aruco']['dictionary'], cfg['aruco'].get('params'))
        from .zerodce import ZeroDCE  # needs torch
        self.zerodce = ZeroDCE(device or cfg.get('device', 'auto'))

    def light_path(self, gray):
        return classical_stage(gray, use_nlm=False)

    def heavy_path(self, bgr):
        return classical_stage(self.zerodce(bgr), use_nlm=True)

    def process(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        brightness, heavy = self.gate.update(float(gray.mean()))
        if heavy:
            enhanced = self.heavy_path(bgr)
            corners, ids = self.detector.detect(enhanced)
            path = 'heavy'
        else:
            enhanced = self.light_path(gray)
            corners, ids = self.detector.detect(enhanced)
            path = 'light'
            if self.fallback and self.target_id not in id_list(ids):
                enhanced = self.heavy_path(bgr)
                corners, ids = self.detector.detect(enhanced)
                path = 'fallback'
        return Result(enhanced, corners, id_list(ids), path, brightness)

    def reset(self):
        """Clear the brightness history, e.g. when switching to a different video."""
        self.gate.buf.clear()
        self.gate.heavy = False
