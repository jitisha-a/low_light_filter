#!/usr/bin/env python3
"""
Shared engine for the DYNAMIC-bag benchmark scripts (bench_dyn_zerodce.py, bench_dyn_sci.py,
bench_dyn_mobileie.py, bench_dyn_classical.py).  Keep it next to bench_common.py.

Bag layout expected (recorded with drive_passes.py):  /image_raw/compressed, /odom, /cmd_vel
with N passes over ONE marker.  Each pass = slow measured run over the marker (+ a fast
return trip that is ignored).

What one run does
-----------------
1. Reads /cmd_vel and cuts the bag into PASSES: a pass is a stretch where the robot is
   commanded to move in the measured direction at the slow speed.  The return trips
   (opposite direction, fast) and the stationary holds are NOT processed or scored.
   Direction is picked automatically (the slower of the two directions = measured pass);
   force it with --pass-sign neg|pos.
2. Runs  decode -> [model] -> classical -> detect  on every frame inside a pass, using the
   same stage timers as the static scripts.
3. Scores per pass (a "crossing"):
     hits           frames in that pass where marker id (default 23) was detected
     success        hits >= --min-hits (default 1)  -> crossing success
     wrong_id       frames in that pass where any OTHER id was detected (false positive)
     first/last/span/gaps   first and last hit frame (index inside the pass), span between
                    them, and how many frames inside the span were missed (flicker).
                    A span much larger than the ~11-15 frame window means a stray hit.
   and summarises over all passes.

Outputs (in --out-dir, default results_dyn):
   <tag>.csv          one row per processed frame (all timing columns + pass, pass_frame)
   <tag>_passes.csv   one row per pass
   summary_dynamic.csv  one row appended per run
"""
import argparse
import bisect
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'static'))  # shared bench_* modules

import bench_common as bc

EPS = 1e-4        # |vx| below this (m/s) counts as "not moving"
GAP = 0.3         # s; a gap this long between /cmd_vel messages ends a pass
CMD_PERIOD = 0.05


# ------------------------------------------------------------------
# /cmd_vel -> passes
# ------------------------------------------------------------------
def read_cmd_vel(bag_path, topic):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_path, storage_id=''),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        sys.exit('Topic %s is not in the bag (needed to find the passes). Topics: %s\n'
                 'Record dynamic bags with drive_passes.py --bag ...' % (topic, ', '.join(types)))
    msg_type = get_message(types[topic])
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    out = []
    while reader.has_next():
        _, data, t_ns = reader.read_next()
        msg = deserialize_message(data, msg_type)
        twist = msg.twist if hasattr(msg, 'twist') else msg     # TwistStamped or Twist
        out.append((t_ns * 1e-9, float(twist.linear.x)))
    return out


def find_passes(msgs, sign_arg, min_len, pad):
    """msgs: [(t, vx)].  Returns (list of (start, end, speed_m_s), sign used)."""
    moving = [(t, v) for t, v in msgs if abs(v) > EPS]
    if not moving:
        sys.exit('/cmd_vel has no motion commands in this bag.')

    med = {}
    const = {}      # share of messages within 10% of the median speed
    for s in (-1, 1):
        a = [abs(v) for _, v in moving if v * s > 0]
        med[s] = float(np.median(a)) if a else None
        const[s] = (float(np.mean([abs(x - med[s]) <= 0.1 * med[s] for x in a])) if a else 0.0)

    if sign_arg == 'neg':
        sgn = -1
    elif sign_arg == 'pos':
        sgn = 1
    else:
        have = [s for s in (-1, 1) if med[s] is not None]
        if len(have) == 1:
            sgn = have[0]
        else:
            # the measured pass runs at ONE constant speed; the return trip ramps down,
            # so its speeds are spread out.  Pick the more constant direction.
            sgn = max(have, key=lambda s: const[s])
            if abs(const[-1] - const[1]) < 0.2:
                print('WARNING: could not tell the pass from the return trip (constant-speed share '
                      '%.0f%% vs %.0f%%). Force it with --pass-sign neg|pos.' % (100 * const[-1], 100 * const[1]))
    print('Constant-speed share: negative %.0f%%, positive %.0f%%' % (100 * const[-1], 100 * const[1]))
    print('Pass direction: %s (median |vx| = %.4f m/s)' %
          ('negative vx' if sgn < 0 else 'positive vx', med[sgn] if med[sgn] else float('nan')))

    segs = []
    start = last = None
    speeds = []
    for t, v in msgs:
        ok = v * sgn > EPS
        if start is not None:
            if t - last > GAP:
                segs.append((start, last + CMD_PERIOD, speeds))
                start = None
            elif not ok:
                segs.append((start, t, speeds))
                start = None
        if ok:
            if start is None:
                start, speeds = t, []
            last = t
            speeds.append(abs(v))
    if start is not None:
        segs.append((start, last + CMD_PERIOD, speeds))

    out = []
    for s, e, sp in segs:
        if e - s >= min_len:
            out.append((s - pad, e + pad, float(np.median(sp))))
    return out


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------
def build_parser(description, default_device):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('bag', help='rosbag2 folder (the one containing metadata.yaml)')
    ap.add_argument('--condition', default='unknown', help='label, e.g. dark / dim / bright / uneven')
    ap.add_argument('--id', type=int, default=23, help='expected marker id (default 23)')
    ap.add_argument('--topic', default='/image_raw/compressed')
    ap.add_argument('--cmd-vel-topic', default='/cmd_vel')
    ap.add_argument('--pass-sign', choices=['auto', 'neg', 'pos'], default='auto',
                    help='which /cmd_vel sign is the measured pass (auto = the slower direction)')
    ap.add_argument('--expect-passes', type=int, default=20,
                    help='warn if a different number of passes is found (0 = no check)')
    ap.add_argument('--min-pass-s', type=float, default=0.5, help='ignore motion segments shorter than this')
    ap.add_argument('--min-hits', type=int, default=1, help='detections needed in a pass to count as a success')
    ap.add_argument('--pad', type=float, default=0.0, help='seconds added before/after each pass window')
    ap.add_argument('--run', type=int, default=1, help='repeat number, goes into file names and CSV')
    ap.add_argument('--warmup', type=int, default=20,
                    help='this many frames are processed first and thrown away (model/cudnn warm-up); scoring uses all pass frames')
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default=default_device)
    ap.add_argument('--threads', type=int, default=0, help='fix OpenCV (and torch) thread count (0 = leave default)')
    ap.add_argument('--out-dir', default='results_dyn')
    ap.add_argument('--save-dir', default=None, help='save annotated comparison PNGs here (separate run from timing)')
    ap.add_argument('--save-every', type=int, default=10, help='with --save-dir, save every Nth processed frame')
    return ap


def main(make_stage, description, default_device='auto', argv=None):
    """make_stage(device_arg, threads) -> bc.ModelStage"""
    args = build_parser(description, default_device).parse_args(argv)
    if args.threads > 0:
        cv2.setNumThreads(args.threads)

    bag_name = os.path.basename(os.path.normpath(args.bag))

    # ---- 1. passes from /cmd_vel ----
    msgs = read_cmd_vel(args.bag, args.cmd_vel_topic)
    passes = find_passes(msgs, args.pass_sign, args.min_pass_s, args.pad)
    if not passes:
        sys.exit('No passes found in /cmd_vel.')
    print('Found %d passes:' % len(passes))
    for k, (s, e, sp) in enumerate(passes):
        print('  pass %2d  %.2f s long  %.3f m/s' % (k + 1, e - s, sp))
    if args.expect_passes and len(passes) != args.expect_passes:
        print('WARNING: expected %d passes but found %d. Check the pass list above '
              '(--pass-sign, --min-pass-s) before trusting the numbers.' % (args.expect_passes, len(passes)))
    speed_cms = 100.0 * float(np.median([p[2] for p in passes]))

    starts = [p[0] for p in passes]
    ends = [p[1] for p in passes]

    # ---- 2. frames that fall inside a pass ----
    frames = []          # (t, payload, pass_index, index inside pass)
    counters = [0] * len(passes)
    for t, payload in bc.iter_bag(args.bag, args.topic):
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and t <= ends[i]:
            frames.append((t, payload, i, counters[i]))
            counters[i] += 1
    if not frames:
        sys.exit('No image frames fall inside the passes - check --topic and the bag with ros2 bag info.')
    print('%d frames inside passes (%.1f per pass)' % (len(frames), len(frames) / len(passes)))

    # ---- 3. run the pipeline ----
    stage = make_stage(args.device, args.threads)
    tag = '%s_%s_%s_%s_run%d' % (stage.name, stage.device, args.condition, bag_name, args.run)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.save_dir:
        print('NOTE: --save-dir is on, so image saving happens between frames. '
              'Use a separate run without it for the final timing numbers.')
    print('Running %s on %s (device=%s, cv2 threads=%d)...' %
          (stage.name, args.bag, stage.device, cv2.getNumThreads()))

    if args.warmup > 0:
        bc.process_frames([(t, p) for t, p, _, _ in frames[:args.warmup]], stage, args.id, False,
                          0, 0, False, None, 1, 'warmup')
        print('  warm-up done (%d frames discarded)' % min(args.warmup, len(frames)))

    rows = bc.process_frames([(t, p) for t, p, _, _ in frames], stage, args.id, False,
                             0, 0, False, args.save_dir, args.save_every, tag)
    if not rows:
        sys.exit('No frames processed.')
    for r in rows:
        _, _, pi, pf = frames[r['frame']]
        r.update({'bag': bag_name, 'condition': args.condition, 'model': stage.name,
                  'device': stage.device, 'run': args.run, 'pass': pi + 1, 'pass_frame': pf})

    frame_csv = os.path.join(args.out_dir, tag + '.csv')
    with open(frame_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['pass', 'pass_frame'] + bc.ROW_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (('%.4f' % v) if isinstance(v, float) and k.endswith('_ms') else v)
                        for k, v in r.items()})

    # ---- 4. score each pass ----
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
        pass_rows.append({
            'bag': bag_name, 'condition': args.condition, 'model': stage.name, 'device': stage.device,
            'run': args.run, 'pass': k + 1, 'frames': len(pr), 'hits': hits,
            'success': int(hits >= args.min_hits), 'wrong_id_frames': wrong,
            'first_hit': first, 'last_hit': last, 'span': span, 'gaps_in_span': gaps,
        })
    passes_csv = os.path.join(args.out_dir, tag + '_passes.csv')
    with open(passes_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pass_rows[0].keys()))
        w.writeheader()
        w.writerows(pass_rows)

    # ---- 5. summary ----
    n_pass = len(pass_rows)
    n_succ = sum(p['success'] for p in pass_rows)
    hits_all = [p['hits'] for p in pass_rows]
    total_hits = sum(hits_all)
    total_frames = sum(p['frames'] for p in pass_rows)
    wrong_total = sum(p['wrong_id_frames'] for p in pass_rows)
    wrong_passes = sum(1 for p in pass_rows if p['wrong_id_frames'] > 0)
    stats, _ = bc.summarize(rows, False)

    print('\n%-5s %7s %6s %8s %9s %10s %6s' % ('pass', 'frames', 'hits', 'success', 'wrong-id', 'first-last', 'gaps'))
    for p in pass_rows:
        fl = '%s-%s' % (p['first_hit'], p['last_hit']) if p['hits'] else '-'
        print('%-5d %7d %6d %8s %9d %10s %6s' % (p['pass'], p['frames'], p['hits'],
                                                  'yes' if p['success'] else 'NO', p['wrong_id_frames'],
                                                  fl, p['gaps_in_span']))

    print('\n=== %s | %s | condition=%s | run %d | device=%s | ~%.1f cm/s ===' %
          (stage.name, bag_name, args.condition, args.run, stage.device, speed_cms))
    print('Crossing success:   %d / %d passes  (%.1f%%)   [success = >= %d detection of id %d]' %
          (n_succ, n_pass, 100.0 * n_succ / n_pass, args.min_hits, args.id))
    print('Frames with id %d detected during passes: %d total  |  per pass mean %.1f, median %.1f, min %d, max %d' %
          (args.id, total_hits, total_hits / n_pass, float(np.median(hits_all)), min(hits_all), max(hits_all)))
    print('False positives (wrong-id frames): %d in %d frames (%.1f per 1000), seen in %d passes' %
          (wrong_total, total_frames, 1000.0 * wrong_total / total_frames, wrong_passes))
    print('\n%-14s %9s %9s %9s' % ('stage (ms)', 'median', 'mean', 'p95'))
    for c in bc.TIME_COLS:
        print('%-14s %9.2f %9.2f %9.2f' % (c, *stats[c]))

    cols = (['bag', 'condition', 'model', 'device', 'run', 'cv2_threads', 'extra', 'speed_cms',
             'n_passes', 'successful_passes', 'crossing_success_rate', 'pass_frames',
             'total_hit_frames', 'hits_per_pass_mean', 'hits_per_pass_median',
             'hits_per_pass_min', 'hits_per_pass_max',
             'wrong_id_frames', 'passes_with_wrong_id', 'false_pos_per_1000']
            + ['%s_%s' % (c, s) for c in bc.TIME_COLS for s in ('median', 'mean', 'p95')])
    row = {
        'bag': bag_name, 'condition': args.condition, 'model': stage.name, 'device': stage.device,
        'run': args.run, 'cv2_threads': cv2.getNumThreads(), 'extra': stage.extra,
        'speed_cms': round(speed_cms, 2), 'n_passes': n_pass, 'successful_passes': n_succ,
        'crossing_success_rate': n_succ / n_pass, 'pass_frames': total_frames,
        'total_hit_frames': total_hits, 'hits_per_pass_mean': total_hits / n_pass,
        'hits_per_pass_median': float(np.median(hits_all)),
        'hits_per_pass_min': min(hits_all), 'hits_per_pass_max': max(hits_all),
        'wrong_id_frames': wrong_total, 'passes_with_wrong_id': wrong_passes,
        'false_pos_per_1000': 1000.0 * wrong_total / total_frames,
    }
    for c in bc.TIME_COLS:
        row['%s_median' % c], row['%s_mean' % c], row['%s_p95' % c] = stats[c]
    summary_path = os.path.join(args.out_dir, 'summary_dynamic.csv')
    new = not os.path.exists(summary_path)
    with open(summary_path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)
    print('\nPer-frame CSV: %s\nPer-pass CSV:  %s\nSummary row appended to: %s' %
          (frame_csv, passes_csv, summary_path))