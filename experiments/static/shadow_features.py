#!/usr/bin/env python3
"""
Candidate "shadow" features per bag, for choosing a contrast gate.  Reads only the raw frames (no model, no
enhancement) and prints, per bag, how each feature is distributed over the frames.  No CSV is written, so the
printed table is all that needs to be sent back.

The features are RATIOS or normalised steps, so they do not simply grow with how bright the scene is (the
absolute tile range in bag_features.py does).  All are computed on a small, heavily blurred copy of the grayscale
frame, so the marker's own black/white pattern is mostly smoothed away and only large lighting differences remain.

  illum_ratio   (p98 + 1) / (p2 + 1) of the blurred frame        big when part of the view is much brighter than another
  tile_ratio    (max tile mean + 1) / (min tile mean + 1), 4x4 tiles
  tile_step     largest |a - b| / (a + b + 1) between neighbouring tiles   0 = even, near 1 = one side is dark
  edge_p99      99th percentile of |gradient| / (blur + 1)   sharpness of the strongest lighting edge

    python3 experiments/static/shadow_features.py ~/exp_bags/exp_static_dim_01 ~/exp_bags/exp_static_dark_01 \
        ~/exp_bags/exp_static_vdark_01 ~/exp_bags/exp_static_uneven_01
"""
import argparse
import os
import sys

import cv2
import numpy as np

import bench_common as bc

FEATS = ['illum_ratio', 'tile_ratio', 'tile_step', 'edge_p99']


def features(gray):
    small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    blur = cv2.GaussianBlur(small, (0, 0), sigmaX=8)
    p2, p98 = np.percentile(blur, [2, 98])
    h, w = blur.shape
    th, tw = h // 4, w // 4
    tiles = blur[:th * 4, :tw * 4].reshape(4, th, 4, tw).mean(axis=(1, 3))
    a = np.concatenate([tiles[:, :-1].ravel(), tiles[:-1, :].ravel()])
    b = np.concatenate([tiles[:, 1:].ravel(), tiles[1:, :].ravel()])
    step = float(np.max(np.abs(a - b) / (a + b + 1.0)))
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    rel = np.sqrt(gx * gx + gy * gy) / (blur + 1.0)
    return {'illum_ratio': float((p98 + 1.0) / (p2 + 1.0)),
            'tile_ratio': float((tiles.max() + 1.0) / (tiles.min() + 1.0)),
            'tile_step': step,
            'edge_p99': float(np.percentile(rel, 99))}


def run_bag(bag, topic, max_frames, smooth):
    name = os.path.basename(os.path.normpath(bag))
    cols = {f: [] for f in FEATS}
    for idx, (t_s, payload) in enumerate(bc.iter_bag(bag, topic)):
        if max_frames and idx >= max_frames:
            break
        bgr = bc.decode(payload)
        if bgr is None:
            continue
        r = features(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        for f in FEATS:
            cols[f].append(r[f])
    if not cols[FEATS[0]]:
        sys.exit('No frames read from %s' % bag)
    return name, {f: np.array(v) for f, v in cols.items()}


def smoothed(v, n):
    if n <= 1 or len(v) < n:
        return v
    k = np.ones(n) / n
    return np.convolve(v, k, mode='valid')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--topic', default='/image_raw/compressed')
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--smooth', type=int, default=15, help='frames averaged, as in the gate (default 15)')
    args = ap.parse_args()

    results = [run_bag(b, args.topic, args.max_frames, args.smooth) for b in args.bags]
    print('\nSmoothed over %d frames.  Columns: min / 5th percentile / median / 95th percentile / max\n' % args.smooth)
    for f in FEATS:
        print(f)
        for name, cols in results:
            s = smoothed(cols[f], args.smooth)
            q = np.percentile(s, [0, 5, 50, 95, 100])
            print('  %-24s %8.3f %8.3f %8.3f %8.3f %8.3f' % ((name[:24],) + tuple(q)))
        print()


if __name__ == '__main__':
    main()