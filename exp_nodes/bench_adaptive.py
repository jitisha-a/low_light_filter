#!/usr/bin/env python3
"""
Adaptive pipeline benchmark (the proposed pipeline).  Replays ONE bag, and for every frame picks a path
from the smoothed brightness of the raw frame:

  light path  (bright enough):  gray -> stretch -> CLAHE -> unsharp -> detect        (no model, no NLM denoising)
  heavy path  (very dark):      Zero-DCE++ -> stretch -> NLM denoising -> CLAHE -> unsharp -> detect

Gate:  brightness = mean of the raw grayscale frame, averaged over the last --smooth frames.
       switch to heavy when it falls below --thresh, back to light when it rises above --thresh + --hyst
       (hysteresis stops the path flipping when the brightness hovers near the threshold).
The gate's own cost (grayscale conversion + mean + averaging) is timed and included in total_ms.

    python3 exp_nodes/bench_adaptive.py ~/exp_bags/exp_static_vdark_01 --condition vdark --device cuda
    python3 exp_nodes/bench_adaptive.py ~/exp_bags/exp_static_dim_01 --condition dim --device cuda --thresh 24

Debug options:  --force light|heavy   always use one path (reproduces the fixed pipelines inside this script).

Outputs (in --out-dir, default results_adaptive):
  adaptive_<condition>_<bag>_run<N>.csv   one row per frame (path, brightness, stage times, detection)
  summary_adaptive.csv                    one row appended per run
The first --warmup frames are excluded from the summary.  Before timing starts, the heavy path is run on a
few frames (discarded) so the GPU warm-up is not charged to the first frame that needs it, as a deployed node
would load and warm the model at start-up.
"""
import argparse
import collections
import csv
import os
import sys
import time

import cv2
import numpy as np

import bench_common as bc

now = time.perf_counter

ROW_COLS = ['bag', 'condition', 'run', 'frame', 'bag_time_s', 'warmup', 'path', 'mean_raw', 'smooth_mean',
            'decode_ms', 'gate_ms', 'pre_ms', 'infer_ms', 'post_ms', 'model_ms',
            'stretch_ms', 'nlm_ms', 'clahe_ms', 'unsharp_ms', 'classical_ms', 'detect_ms',
            'sum_stages_ms', 'total_ms', 'unaccounted_ms',
            'n_markers', 'ids', 'detected_expected', 'wrong_id']
TIME_COLS = ['decode_ms', 'gate_ms', 'model_ms', 'classical_ms', 'detect_ms', 'total_ms']


class Gate:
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


def build_parser():
    ap = argparse.ArgumentParser(description='Adaptive pipeline benchmark on one rosbag2 bag')
    ap.add_argument('bag', help='rosbag2 folder')
    ap.add_argument('--condition', default='unknown')
    ap.add_argument('--id', type=int, default=23)
    ap.add_argument('--no-marker', action='store_true', help='bag has NO marker: every detection is a false positive')
    ap.add_argument('--topic', default='/image_raw/compressed')
    ap.add_argument('--run', type=int, default=1)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto', help='device of the heavy-path model')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--thresh', type=float, default=24.0,
                    help='switch to the heavy path when smoothed mean brightness < this (0-255 scale)')
    ap.add_argument('--hyst', type=float, default=2.0, help='switch back to light only above thresh + hyst')
    ap.add_argument('--smooth', type=int, default=15, help='frames averaged for the brightness (15 = 0.5 s at 30 fps)')
    ap.add_argument('--force', choices=['auto', 'light', 'heavy'], default='auto')
    ap.add_argument('--out-dir', default='results_adaptive')
    return ap


def run(args, heavy_stage, frames=None):
    """heavy_stage: a bc.ModelStage (Zero-DCE++).  frames: optional iterable of (t, payload) for testing."""
    if frames is None:
        frames = bc.iter_bag(args.bag, args.topic)
    bag_name = os.path.basename(os.path.normpath(args.bag))
    frames = list(frames)
    if args.max_frames:
        frames = frames[:args.max_frames]
    if not frames:
        sys.exit('No frames read - check the topic with: ros2 bag info %s' % args.bag)

    # ---- warm-up of the heavy path (discarded) ----
    n_wu = min(5, len(frames))
    for _, payload in frames[:n_wu]:
        bgr = bc.decode(payload)
        if bgr is None:
            continue
        x = heavy_stage.pre(bgr)
        heavy_stage.sync()
        y = heavy_stage.infer(x)
        heavy_stage.sync()
        g = heavy_stage.post(y)
        bc.run_classical_timed(g, True)

    gate = Gate(args.thresh, args.hyst, args.smooth)
    rows = []
    t_first = frames[0][0]
    for idx, (t_s, payload) in enumerate(frames):
        T0 = now()
        bgr = bc.decode(payload)
        T1 = now()
        if bgr is None:
            continue
        # ---- gate ----
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_raw = float(gray.mean())
        smooth_mean, heavy = gate.update(mean_raw)
        if args.force == 'light':
            heavy = False
        elif args.force == 'heavy':
            heavy = True
        T2 = now()
        # ---- chosen path ----
        if heavy:
            x = heavy_stage.pre(bgr)
            heavy_stage.sync()
            T3 = now()
            y = heavy_stage.infer(x)
            heavy_stage.sync()
            T4 = now()
            model_gray = heavy_stage.post(y)
            T5 = now()
            filtered, (c_stretch, c_nlm, c_clahe, c_unsharp) = bc.run_classical_timed(model_gray, True)
        else:
            T3 = T4 = T5 = T2
            filtered, (c_stretch, c_nlm, c_clahe, c_unsharp) = bc.run_classical_timed(gray, False)
        T6 = now()
        corners, ids = bc.detect_markers(filtered)
        T7 = now()

        found = bc.id_list(ids)
        if args.no_marker:
            hit, wrong = 0, int(len(found) > 0)
        else:
            hit = int(args.id in found)
            wrong = int(any(i != args.id for i in found))
        decode_ms, gate_ms = (T1 - T0) * 1e3, (T2 - T1) * 1e3
        pre_ms, infer_ms, post_ms = (T3 - T2) * 1e3, (T4 - T3) * 1e3, (T5 - T4) * 1e3
        classical_ms = c_stretch + c_nlm + c_clahe + c_unsharp
        detect_ms = (T7 - T6) * 1e3
        total_ms = (T7 - T0) * 1e3
        sum_stages = decode_ms + gate_ms + pre_ms + infer_ms + post_ms + classical_ms + detect_ms
        rows.append({
            'bag': bag_name, 'condition': args.condition, 'run': args.run, 'frame': idx,
            'bag_time_s': round(t_s - t_first, 4), 'warmup': int(idx < args.warmup),
            'path': 'heavy' if heavy else 'light', 'mean_raw': round(mean_raw, 3), 'smooth_mean': round(smooth_mean, 3),
            'decode_ms': decode_ms, 'gate_ms': gate_ms, 'pre_ms': pre_ms, 'infer_ms': infer_ms, 'post_ms': post_ms,
            'model_ms': pre_ms + infer_ms + post_ms,
            'stretch_ms': c_stretch, 'nlm_ms': c_nlm, 'clahe_ms': c_clahe, 'unsharp_ms': c_unsharp,
            'classical_ms': classical_ms, 'detect_ms': detect_ms,
            'sum_stages_ms': sum_stages, 'total_ms': total_ms, 'unaccounted_ms': total_ms - sum_stages,
            'n_markers': len(found), 'ids': ';'.join(str(i) for i in found),
            'detected_expected': hit, 'wrong_id': wrong,
        })
        if (idx + 1) % 200 == 0:
            print('  %d frames done...' % (idx + 1))

    os.makedirs(args.out_dir, exist_ok=True)
    tag = 'adaptive_%s_%s_run%d' % (args.condition, bag_name, args.run)
    frame_csv = os.path.join(args.out_dir, tag + '.csv')
    with open(frame_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ROW_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (('%.4f' % v) if isinstance(v, float) and k.endswith('_ms') else v) for k, v in r.items()})

    use = [r for r in rows if not r['warmup']]
    if not use:
        sys.exit('No frames left after warm-up - lower --warmup.')
    n = len(use)
    heavy_rows = [r for r in use if r['path'] == 'heavy']
    light_rows = [r for r in use if r['path'] == 'light']
    switches = sum(1 for a, b in zip(use, use[1:]) if a['path'] != b['path'])
    det = sum(r['detected_expected'] for r in use) / n
    wrong = sum(r['wrong_id'] for r in use)

    def stat(rs, c):
        if not rs:
            return ('', '', '')
        v = np.array([r[c] for r in rs])
        return (float(np.median(v)), float(v.mean()), float(np.percentile(v, 95)))

    print('\n=== adaptive | %s | condition=%s | run %d | model device=%s | thresh=%.1f hyst=%.1f smooth=%d force=%s ===' %
          (bag_name, args.condition, args.run, heavy_stage.device, args.thresh, args.hyst, args.smooth, args.force))
    print('Frames used (after %d warm-up): %d' % (args.warmup, n))
    if args.no_marker:
        print('No-marker bag: detections are all false positives.')
    else:
        print('Detection rate (id %d): %.1f%%' % (args.id, 100 * det))
    print('Wrong-id frames: %d  (%.1f per 1000 frames)' % (wrong, 1000.0 * wrong / n))
    print('Heavy path used on %.1f%% of frames (%d heavy, %d light); %d path switches' %
          (100.0 * len(heavy_rows) / n, len(heavy_rows), len(light_rows), switches))
    print('\n%-14s %9s %9s %9s     %s' % ('stage (ms)', 'median', 'mean', 'p95', '(all frames)'))
    for c in TIME_COLS:
        print('%-14s %9.2f %9.2f %9.2f' % ((c,) + stat(use, c)))
    for name, rs in (('light', light_rows), ('heavy', heavy_rows)):
        if rs:
            print('total_ms on %s path: median %.2f, mean %.2f, p95 %.2f (%d frames)' % ((name,) + stat(rs, 'total_ms') + (len(rs),)))
    print('Largest |total - sum of stages|: %.3f ms' % max(abs(r['unaccounted_ms']) for r in use))

    cols = (['bag', 'condition', 'run', 'model_device', 'thresh', 'hyst', 'smooth', 'force', 'n_frames',
             'detection_rate', 'wrong_id_frames', 'false_pos_per_1000', 'heavy_fraction', 'path_switches',
             'total_ms_light_median', 'total_ms_heavy_median']
            + ['%s_%s' % (c, s) for c in TIME_COLS for s in ('median', 'mean', 'p95')])
    row = {'bag': bag_name, 'condition': args.condition, 'run': args.run, 'model_device': heavy_stage.device,
           'thresh': args.thresh, 'hyst': args.hyst, 'smooth': args.smooth, 'force': args.force, 'n_frames': n,
           'detection_rate': '' if args.no_marker else det, 'wrong_id_frames': wrong,
           'false_pos_per_1000': 1000.0 * wrong / n, 'heavy_fraction': len(heavy_rows) / n, 'path_switches': switches,
           'total_ms_light_median': stat(light_rows, 'total_ms')[0], 'total_ms_heavy_median': stat(heavy_rows, 'total_ms')[0]}
    for c in TIME_COLS:
        row['%s_median' % c], row['%s_mean' % c], row['%s_p95' % c] = stat(use, c)
    path = os.path.join(args.out_dir, 'summary_adaptive.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)
    print('\nPer-frame CSV: %s\nSummary row appended to: %s' % (frame_csv, path))


if __name__ == '__main__':
    args = build_parser().parse_args()
    if args.threads > 0:
        cv2.setNumThreads(args.threads)
    from bench_zerodce import ZeroDCEStage       # heavy-path model (needs torch)
    stage = ZeroDCEStage(args.device, args.threads)
    print('Adaptive pipeline on %s (model device=%s, cv2 threads=%d)...' % (args.bag, stage.device, cv2.getNumThreads()))
    run(args, stage)