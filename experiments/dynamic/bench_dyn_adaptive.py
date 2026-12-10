#!/usr/bin/env python3
"""
Dynamic-bag benchmark: the adaptive pipeline (brightness gate + detection fallback).  Same pass detection, frames
and scoring as the other bench_dyn_*.py scripts, so the numbers are directly comparable with them.

    python3 experiments/dynamic/bench_dyn_adaptive.py ~/exp_bags/exp_dyn_dark_2cms_01 --condition dark --device cuda

Only frames inside a pass are processed (as in the other dynamic scripts); the brightness average runs over those
frames in order, so it carries across the gap between passes.
Outputs (in --out-dir, default results_dyn_adaptive):
  adaptive_<condition>_<bag>_run<N>.csv         one row per frame (pass, path, stage times, detection)
  adaptive_<condition>_<bag>_run<N>_passes.csv  one row per pass
  summary_dynamic.csv                           one row appended per run
"""
import bisect
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'static'))  # shared bench_* modules

import bench_common as bc
import bench_dyn_common as dyn
import bench_adaptive as ba


def main():
    ap = dyn.build_parser('Dynamic-bag benchmark: adaptive pipeline', 'cuda')
    ap.add_argument('--thresh', type=float, default=24.0)
    ap.add_argument('--hyst', type=float, default=2.0)
    ap.add_argument('--smooth', type=int, default=15)
    ap.add_argument('--no-fallback', action='store_true')
    args = ap.parse_args()
    args.out_dir = args.out_dir if args.out_dir != 'results_dyn' else 'results_dyn_adaptive'
    args.no_marker = False
    args.force = 'auto'
    args.warmup = 0            # the heavy path is warmed up inside process_rows
    if args.threads > 0:
        cv2.setNumThreads(args.threads)
    bag_name = os.path.basename(os.path.normpath(args.bag))

    # ---- passes from /cmd_vel ----
    msgs = dyn.read_cmd_vel(args.bag, args.cmd_vel_topic)
    passes = dyn.find_passes(msgs, args.pass_sign, args.min_pass_s, args.pad)
    if not passes:
        sys.exit('No passes found in /cmd_vel.')
    print('Found %d passes' % len(passes))
    if args.expect_passes and len(passes) != args.expect_passes:
        print('WARNING: expected %d passes but found %d.' % (args.expect_passes, len(passes)))
    speed_cms = 100.0 * float(np.median([p[2] for p in passes]))
    starts = [p[0] for p in passes]
    ends = [p[1] for p in passes]

    # ---- frames inside a pass ----
    frames, meta = [], []
    counters = [0] * len(passes)
    for t, payload in bc.iter_bag(args.bag, args.topic):
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and t <= ends[i]:
            frames.append((t, payload))
            meta.append((i, counters[i]))
            counters[i] += 1
    if not frames:
        sys.exit('No image frames fall inside the passes.')
    print('%d frames inside passes (%.1f per pass)' % (len(frames), len(frames) / len(passes)))

    from bench_zerodce import ZeroDCEStage
    stage = ZeroDCEStage(args.device, args.threads)
    print('Running adaptive pipeline on %s (model device=%s)...' % (bag_name, stage.device))
    rows = ba.process_rows(args, stage, frames)
    for r in rows:
        pi, pf = meta[r['frame']]
        r.update({'pass': pi + 1, 'pass_frame': pf})

    os.makedirs(args.out_dir, exist_ok=True)
    tag = 'adaptive_%s_%s_run%d' % (args.condition, bag_name, args.run)
    frame_csv = os.path.join(args.out_dir, tag + '.csv')
    with open(frame_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['pass', 'pass_frame'] + ba.ROW_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (('%.4f' % v) if isinstance(v, float) and k.endswith('_ms') else v) for k, v in r.items()})

    # ---- score each pass ----
    pass_rows = []
    for k in range(len(passes)):
        pr = [r for r in rows if r['pass'] == k + 1]
        hit_idx = [r['pass_frame'] for r in pr if r['detected_expected']]
        hits = len(hit_idx)
        wrong = sum(r['wrong_id'] for r in pr)
        if hit_idx:
            first, last = min(hit_idx), max(hit_idx)
            span = last - first + 1
            gaps = span - hits
        else:
            first = last = span = gaps = ''
        pass_rows.append({'bag': bag_name, 'condition': args.condition, 'model': 'adaptive', 'run': args.run,
                          'pass': k + 1, 'frames': len(pr), 'hits': hits, 'success': int(hits >= args.min_hits),
                          'wrong_id_frames': wrong, 'first_hit': first, 'last_hit': last, 'span': span,
                          'gaps_in_span': gaps,
                          'fallback_frames': sum(1 for r in pr if r['path'] == 'fallback'),
                          'heavy_frames': sum(1 for r in pr if r['path'] == 'heavy')})
    passes_csv = os.path.join(args.out_dir, tag + '_passes.csv')
    with open(passes_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pass_rows[0].keys()))
        w.writeheader()
        w.writerows(pass_rows)

    n_pass = len(pass_rows)
    n_succ = sum(p['success'] for p in pass_rows)
    hits_all = [p['hits'] for p in pass_rows]
    total_hits = sum(hits_all)
    total_frames = sum(p['frames'] for p in pass_rows)
    wrong_total = sum(p['wrong_id_frames'] for p in pass_rows)
    wrong_passes = sum(1 for p in pass_rows if p['wrong_id_frames'] > 0)
    n_fb = sum(p['fallback_frames'] for p in pass_rows)
    n_hv = sum(p['heavy_frames'] for p in pass_rows)

    print('\n%-5s %7s %6s %8s %9s %10s %6s %9s' % ('pass', 'frames', 'hits', 'success', 'wrong-id', 'first-last', 'gaps', 'fallback'))
    for p in pass_rows:
        fl = '%s-%s' % (p['first_hit'], p['last_hit']) if p['hits'] else '-'
        print('%-5d %7d %6d %8s %9d %10s %6s %9d' % (p['pass'], p['frames'], p['hits'], 'yes' if p['success'] else 'NO',
                                                    p['wrong_id_frames'], fl, p['gaps_in_span'], p['fallback_frames']))
    print('\n=== adaptive | %s | condition=%s | run %d | device=%s | ~%.1f cm/s ===' %
          (bag_name, args.condition, args.run, stage.device, speed_cms))
    print('Crossing success:   %d / %d passes  (%.1f%%)' % (n_succ, n_pass, 100.0 * n_succ / n_pass))
    print('Frames with id %d detected during passes: %d total  |  per pass mean %.2f, median %.1f, min %d, max %d' %
          (args.id, total_hits, total_hits / n_pass, float(np.median(hits_all)), min(hits_all), max(hits_all)))
    print('False positives (wrong-id frames): %d in %d frames (%.1f per 1000), seen in %d passes' %
          (wrong_total, total_frames, 1000.0 * wrong_total / total_frames, wrong_passes))
    print('Straight to heavy: %d frames; fallback to heavy: %d frames (%.1f%% of all frames)' %
          (n_hv, n_fb, 100.0 * n_fb / total_frames))

    stats = {}
    for c in ('decode_ms', 'gate_ms', 'model_ms', 'classical_ms', 'detect_ms', 'total_ms'):
        v = np.array([r[c] for r in rows])
        stats[c] = (float(np.median(v)), float(v.mean()), float(np.percentile(v, 95)))
        print('%-14s %9.2f %9.2f %9.2f' % ((c,) + stats[c]))

    cols = (['bag', 'condition', 'model', 'device', 'run', 'speed_cms', 'n_passes', 'successful_passes',
             'crossing_success_rate', 'pass_frames', 'total_hit_frames', 'hits_per_pass_mean', 'hits_per_pass_median',
             'hits_per_pass_min', 'hits_per_pass_max', 'wrong_id_frames', 'passes_with_wrong_id', 'false_pos_per_1000',
             'heavy_frames', 'fallback_frames']
            + ['%s_%s' % (c, s) for c in stats for s in ('median', 'mean', 'p95')])
    row = {'bag': bag_name, 'condition': args.condition, 'model': 'adaptive', 'device': stage.device, 'run': args.run,
           'speed_cms': round(speed_cms, 2), 'n_passes': n_pass, 'successful_passes': n_succ,
           'crossing_success_rate': n_succ / n_pass, 'pass_frames': total_frames, 'total_hit_frames': total_hits,
           'hits_per_pass_mean': total_hits / n_pass, 'hits_per_pass_median': float(np.median(hits_all)),
           'hits_per_pass_min': min(hits_all), 'hits_per_pass_max': max(hits_all), 'wrong_id_frames': wrong_total,
           'passes_with_wrong_id': wrong_passes, 'false_pos_per_1000': 1000.0 * wrong_total / total_frames,
           'heavy_frames': n_hv, 'fallback_frames': n_fb}
    for c, (m, a_, p) in stats.items():
        row['%s_median' % c], row['%s_mean' % c], row['%s_p95' % c] = m, a_, p
    summary_path = os.path.join(args.out_dir, 'summary_dynamic.csv')
    new = not os.path.exists(summary_path)
    with open(summary_path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)
    print('\nPer-frame CSV: %s\nPer-pass CSV:  %s\nSummary row appended to: %s' % (frame_csv, passes_csv, summary_path))


if __name__ == '__main__':
    main()