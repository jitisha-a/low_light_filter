#!/usr/bin/env python3
"""
Adaptive pipeline benchmark (the proposed pipeline).  Replays ONE bag.  For every frame:

  1. Brightness gate: the mean of the raw grayscale frame, averaged over the last --smooth frames.
       Below --thresh the frame goes straight to the HEAVY path; back to light only above --thresh + --hyst.
  2. Otherwise the LIGHT path runs.  If id 23 is not found on the light result, the HEAVY path is run on the same
     frame and its result is used (fallback).  This is what covers uneven shadows in a bright scene.

  light path:  gray -> stretch -> CLAHE -> unsharp -> detect                         (no model, no NLM denoising)
  heavy path:  Zero-DCE++ -> stretch -> NLM denoising -> CLAHE -> unsharp -> detect

A frame is recorded as path 'light' (light found the marker), 'heavy' (sent there by the brightness gate) or
'fallback' (light missed, heavy rerun).  The time of a fallback frame is the sum of both paths.
The gate's own cost (grayscale conversion, mean, averaging) is timed and included in total_ms.

    python3 experiments/dynamic/bench_adaptive.py ~/exp_bags/exp_static_uneven_01 --condition uneven --device cuda

Options:  --no-fallback   brightness gate only (the first version, no retry)
          --force light|heavy   always use one path (no gate, no fallback; reproduces the fixed pipelines)

Outputs (in --out-dir, default results_adaptive_fb):
  adaptive_<condition>_<bag>_run<N>.csv   one row per frame (path, reason, brightness, stage times, detection)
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

ROW_COLS = ['bag', 'condition', 'run', 'frame', 'bag_time_s', 'warmup', 'path', 'reason', 'mean_raw', 'smooth_mean',
            'decode_ms', 'gate_ms', 'pre_ms', 'infer_ms', 'post_ms', 'model_ms',
            'stretch_ms', 'nlm_ms', 'clahe_ms', 'unsharp_ms', 'classical_ms', 'detect_ms',
            'sum_stages_ms', 'total_ms', 'unaccounted_ms',
            'n_markers', 'ids', 'detected_expected', 'wrong_id']
TIME_COLS = ['decode_ms', 'gate_ms', 'model_ms', 'classical_ms', 'detect_ms', 'total_ms']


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
    ap.add_argument('--smooth', type=int, default=15, help='frames averaged for brightness (15 = 0.5 s at 30 fps)')
    ap.add_argument('--no-fallback', action='store_true', help='brightness gate only: no heavy retry after a light miss')
    ap.add_argument('--force', choices=['auto', 'light', 'heavy'], default='auto')
    ap.add_argument('--out-dir', default='results_adaptive_fb')
    return ap


def process_rows(args, heavy_stage, frames):
    """Runs the adaptive pipeline over a list of (t, payload) frames and returns one row (dict) per frame."""
    bag_name = os.path.basename(os.path.normpath(args.bag))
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

    def heavy_path(bgr):
        t0 = now()
        x = heavy_stage.pre(bgr)
        heavy_stage.sync()
        t1 = now()
        y = heavy_stage.infer(x)
        heavy_stage.sync()
        t2 = now()
        g = heavy_stage.post(y)
        t3 = now()
        filtered, c = bc.run_classical_timed(g, True)
        return filtered, c, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3

    for idx, (t_s, payload) in enumerate(frames):
        T0 = now()
        bgr = bc.decode(payload)
        T1 = now()
        if bgr is None:
            continue
        # ---- brightness gate ----
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_raw = float(gray.mean())
        smooth_mean, heavy = gate.update(mean_raw)
        reason = 'brightness' if heavy else 'none'
        if args.force == 'light':
            heavy, reason = False, 'forced'
        elif args.force == 'heavy':
            heavy, reason = True, 'forced'
        T2 = now()
        # ---- chosen path ----
        pre_ms = infer_ms = post_ms = detect_ms = 0.0
        cs = [0.0, 0.0, 0.0, 0.0]
        if heavy:
            filtered, c, pre_ms, infer_ms, post_ms = heavy_path(bgr)
            cs = [x + y for x, y in zip(cs, c)]
            Ta = now()
            corners, ids = bc.detect_markers(filtered)
            detect_ms += (now() - Ta) * 1e3
            path = 'heavy'
        else:
            filtered, c = bc.run_classical_timed(gray, False)
            cs = [x + y for x, y in zip(cs, c)]
            Ta = now()
            corners, ids = bc.detect_markers(filtered)
            detect_ms += (now() - Ta) * 1e3
            path = 'light'
            # ---- fallback: light missed the marker -> heavy path on the same frame ----
            if not args.no_fallback and args.force == 'auto' and args.id not in bc.id_list(ids):
                filtered, c, pre_ms, infer_ms, post_ms = heavy_path(bgr)
                cs = [x + y for x, y in zip(cs, c)]
                Ta = now()
                corners, ids = bc.detect_markers(filtered)
                detect_ms += (now() - Ta) * 1e3
                path, reason = 'fallback', 'light_miss'
        T7 = now()

        found = bc.id_list(ids)
        if args.no_marker:
            hit, wrong = 0, int(len(found) > 0)
        else:
            hit = int(args.id in found)
            wrong = int(any(i != args.id for i in found))
        decode_ms, gate_ms = (T1 - T0) * 1e3, (T2 - T1) * 1e3
        c_stretch, c_nlm, c_clahe, c_unsharp = cs
        classical_ms = c_stretch + c_nlm + c_clahe + c_unsharp
        total_ms = (T7 - T0) * 1e3
        sum_stages = decode_ms + gate_ms + pre_ms + infer_ms + post_ms + classical_ms + detect_ms
        rows.append({
            'bag': bag_name, 'condition': args.condition, 'run': args.run, 'frame': idx,
            'bag_time_s': round(t_s - t_first, 4), 'warmup': int(idx < args.warmup),
            'path': path, 'reason': reason,
            'mean_raw': round(mean_raw, 3), 'smooth_mean': round(smooth_mean, 3),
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

    return rows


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
    rows = process_rows(args, heavy_stage, frames)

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
    rows_by = {p: [r for r in use if r['path'] == p] for p in ('light', 'heavy', 'fallback')}
    n_gate_light = len(rows_by['light']) + len(rows_by['fallback'])
    switches = sum(1 for a_, b_ in zip(use, use[1:]) if (a_['path'] == 'heavy') != (b_['path'] == 'heavy'))
    det = sum(r['detected_expected'] for r in use) / n
    wrong = sum(r['wrong_id'] for r in use)

    def stat(rs, c):
        if not rs:
            return ('', '', '')
        v = np.array([r[c] for r in rs])
        return (float(np.median(v)), float(v.mean()), float(np.percentile(v, 95)))

    print('\n=== adaptive | %s | condition=%s | run %d | model device=%s | thresh=%.1f hyst=%.1f smooth=%d '
          'fallback=%s force=%s ===' %
          (bag_name, args.condition, args.run, heavy_stage.device, args.thresh, args.hyst, args.smooth,
           'off' if args.no_fallback else 'on', args.force))
    print('Frames used (after %d warm-up): %d' % (args.warmup, n))
    if args.no_marker:
        print('No-marker bag: detections are all false positives.')
    else:
        print('Detection rate (id %d): %.1f%%' % (args.id, 100 * det))
    print('Wrong-id frames: %d  (%.1f per 1000 frames)' % (wrong, 1000.0 * wrong / n))
    print('Straight to heavy (brightness gate): %d frames (%.1f%%)' % (len(rows_by['heavy']), 100.0 * len(rows_by['heavy']) / n))
    print('Stayed on light path: %d frames (%.1f%%); fallback to heavy after a light miss: %d frames (%.1f%% of all frames, %.1f%% of frames the gate sent to light)' %
          (len(rows_by['light']), 100.0 * len(rows_by['light']) / n, len(rows_by['fallback']),
           100.0 * len(rows_by['fallback']) / n, 100.0 * len(rows_by['fallback']) / max(1, n_gate_light)))
    print('Brightness-gate path switches: %d' % switches)
    print('\n%-14s %9s %9s %9s     %s' % ('stage (ms)', 'median', 'mean', 'p95', '(all frames)'))
    for c in TIME_COLS:
        print('%-14s %9.2f %9.2f %9.2f' % ((c,) + stat(use, c)))
    for name in ('light', 'heavy', 'fallback'):
        rs = rows_by[name]
        if rs:
            print('total_ms on %s: median %.2f, mean %.2f, p95 %.2f (%d frames)' % ((name,) + stat(rs, 'total_ms') + (len(rs),)))
    print('Largest |total - sum of stages|: %.3f ms' % max(abs(r['unaccounted_ms']) for r in use))

    cols = (['bag', 'condition', 'run', 'model_device', 'thresh', 'hyst', 'smooth', 'fallback', 'force', 'n_frames',
             'detection_rate', 'wrong_id_frames', 'false_pos_per_1000', 'heavy_fraction', 'fallback_fraction',
             'fallback_of_light', 'path_switches',
             'total_ms_light_median', 'total_ms_heavy_median', 'total_ms_fallback_median']
            + ['%s_%s' % (c, s) for c in TIME_COLS for s in ('median', 'mean', 'p95')])
    row = {'bag': bag_name, 'condition': args.condition, 'run': args.run, 'model_device': heavy_stage.device,
           'thresh': args.thresh, 'hyst': args.hyst, 'smooth': args.smooth,
           'fallback': 'off' if args.no_fallback else 'on',
           'force': args.force, 'n_frames': n,
           'detection_rate': '' if args.no_marker else det, 'wrong_id_frames': wrong,
           'false_pos_per_1000': 1000.0 * wrong / n, 'heavy_fraction': len(rows_by['heavy']) / n,
           'fallback_fraction': len(rows_by['fallback']) / n,
           'fallback_of_light': len(rows_by['fallback']) / max(1, n_gate_light),
           'path_switches': switches,
           'total_ms_light_median': stat(rows_by['light'], 'total_ms')[0],
           'total_ms_heavy_median': stat(rows_by['heavy'], 'total_ms')[0],
           'total_ms_fallback_median': stat(rows_by['fallback'], 'total_ms')[0]}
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