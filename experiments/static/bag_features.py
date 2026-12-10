#!/usr/bin/env python3
"""
Per-frame lighting features of a bag, for choosing the switching rule of the adaptive pipeline.
Reads only the raw frames (no model, no enhancement), so it is fast and independent of the pipeline runs.
Frame numbers (column 'frame') are the same indices the bench_*.py CSVs use, so the files can be joined on
(bag, frame).

    python3 experiments/static/bag_features.py ~/exp_bags/exp_static_dark_01 [more bags...] --out-dir results_features

Columns (all on the grayscale raw frame, 0-255):
  mean, std                 global brightness and contrast
  p1, p99, spread           1st / 99th percentile and their gap (the stretch step uses these)
  frac_lt16, frac_lt64      share of very dark / dark pixels
  tile_std, tile_range      spread of the 4x4 tile means (how uneven the lighting is; the CLAHE grid)
  t_basic_ms, t_pct_ms, t_tile_ms   cost of computing each group = the cost of the switch itself
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

import bench_common as bc

now = time.perf_counter
COLS = ['bag', 'frame', 'bag_time_s', 'mean', 'std', 'p1', 'p99', 'spread', 'frac_lt16', 'frac_lt64',
        'tile_std', 'tile_range', 't_basic_ms', 't_pct_ms', 't_tile_ms']


def features(gray):
    t0 = now()
    mean = float(gray.mean())
    std = float(gray.std())
    f16 = float((gray < 16).mean())
    f64 = float((gray < 64).mean())
    t1 = now()
    p1, p99 = np.percentile(gray, [1, 99])
    t2 = now()
    h, w = gray.shape
    th, tw = h // 4, w // 4
    tiles = gray[:th * 4, :tw * 4].reshape(4, th, 4, tw).mean(axis=(1, 3))
    t3 = now()
    return {'mean': mean, 'std': std, 'p1': float(p1), 'p99': float(p99), 'spread': float(p99 - p1),
            'frac_lt16': f16, 'frac_lt64': f64,
            'tile_std': float(tiles.std()), 'tile_range': float(tiles.max() - tiles.min()),
            't_basic_ms': (t1 - t0) * 1e3, 't_pct_ms': (t2 - t1) * 1e3, 't_tile_ms': (t3 - t2) * 1e3}


def run_bag(bag, topic, out_dir, max_frames=0):
    name = os.path.basename(os.path.normpath(bag))
    rows = []
    t_first = None
    for idx, (t_s, payload) in enumerate(bc.iter_bag(bag, topic)):
        if max_frames and idx >= max_frames:
            break
        if t_first is None:
            t_first = t_s
        bgr = bc.decode(payload)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        r = features(gray)
        r.update({'bag': name, 'frame': idx, 'bag_time_s': round(t_s - t_first, 4)})
        rows.append(r)
    if not rows:
        sys.exit('No frames read from %s' % bag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + '_features.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (('%.5f' % v) if isinstance(v, float) else v) for k, v in r.items()})
    m = np.array([r['mean'] for r in rows])
    print('%s: %d frames | mean %.1f (min %.1f, max %.1f) | spread median %.1f | tile_range median %.1f -> %s' %
          (name, len(rows), m.mean(), m.min(), m.max(),
           np.median([r['spread'] for r in rows]), np.median([r['tile_range'] for r in rows]), path))


def main(argv=None):
    ap = argparse.ArgumentParser(description='Per-frame lighting features of rosbag2 camera bags')
    ap.add_argument('bags', nargs='+', help='rosbag2 folders')
    ap.add_argument('--topic', default='/image_raw/compressed')
    ap.add_argument('--out-dir', default='results_features')
    ap.add_argument('--max-frames', type=int, default=0)
    args = ap.parse_args(argv)
    for b in args.bags:
        run_bag(b, args.topic, args.out_dir, args.max_frames)


if __name__ == '__main__':
    main()
