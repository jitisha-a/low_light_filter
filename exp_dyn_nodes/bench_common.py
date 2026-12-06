#!/usr/bin/env python3
"""
Shared engine for the static-bag benchmark scripts (bench_zerodce.py, bench_sci.py,
bench_mobileie.py, bench_classical.py).  Keep this file next to them in nodes/.

What one run does
-----------------
Reads every frame of ONE bag, runs   decode -> [model: pre/infer/post] -> classical -> detect
on each frame, with a timer around every stage, and writes one CSV row per frame.
At the end it prints a summary and appends one row to <out-dir>/summary.csv.

Assumption for static bags: the marker (default id 23) is fully in view in EVERY frame.
  * detection rate      = frames where id 23 was found / frames (after warm-up)
  * false-positive frame = any detected id that is NOT 23 (wrong id)
  * --no-marker         = bag has no marker at all: every detection is a false positive

Stages (all in ms, wall clock, time.perf_counter):
  decode_ms    JPEG bytes -> BGR image (or raw Image msg -> BGR)
  pre_ms       model input prep (BGR->RGB, float, crop, to tensor, copy to device).
               For the classical-only baseline this is just BGR->gray.
  infer_ms     network forward pass only
  post_ms      output -> uint8 -> BGR -> gray
  model_ms     pre + infer + post
  stretch_ms / nlm_ms / clahe_ms / unsharp_ms    the four classical steps
  classical_ms their sum
  detect_ms    cv2.aruco detectMarkers on the final image
  total_ms     one outer timer around everything above
  unaccounted_ms  total - sum of stages (timer overhead; should be tiny)
Not timed: reading the bag, CSV writing, saving images, the optional raw detection.
On GPU, the device is synchronised before every timer read so GPU work is charged
to the stage that launched it.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

now = time.perf_counter

# ------------------------------------------------------------------
# aruco detector (same dictionary / parameters as the ROS nodes)
# ------------------------------------------------------------------
try:
    _dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
except AttributeError:
    _dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

try:
    _params = cv2.aruco.DetectorParameters_create()
except AttributeError:
    _params = cv2.aruco.DetectorParameters()
_params.adaptiveThreshConstant = 3
_params.adaptiveThreshWinSizeMin = 3
_params.adaptiveThreshWinSizeMax = 35
_params.adaptiveThreshWinSizeStep = 4
_params.minMarkerPerimeterRate = 0.02
_params.polygonalApproxAccuracyRate = 0.04
_params.errorCorrectionRate = 0.7

if hasattr(cv2.aruco, 'ArucoDetector'):
    _detector_obj = cv2.aruco.ArucoDetector(_dictionary, _params)

    def detect_markers(gray):
        corners, ids, _ = _detector_obj.detectMarkers(gray)
        return corners, ids
else:
    def detect_markers(gray):
        corners, ids, _ = cv2.aruco.detectMarkers(gray, _dictionary, parameters=_params)
        return corners, ids

_clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))


# ------------------------------------------------------------------
# classical pipeline (identical operations to run_classical_pipeline in the nodes),
# with a timer between steps
# ------------------------------------------------------------------
def run_classical_timed(gray_u8, use_nlm=True, use_classical=True):
    if not use_classical:      # --no-classical ablation: detector sees the model output directly
        return gray_u8, (0.0, 0.0, 0.0, 0.0)
    t0 = now()
    gray_f = gray_u8.astype(np.float32)
    p_low, p_high = np.percentile(gray_f, [1, 99])
    if p_high - p_low < 1e-3:
        p_high = p_low + 1e-3
    stretched = np.clip((gray_f - p_low) / (p_high - p_low) * 255.0, 0, 255).astype(np.uint8)
    t1 = now()
    if use_nlm:
        denoised = cv2.fastNlMeansDenoising(stretched, h=15, templateWindowSize=7, searchWindowSize=21)
    else:                      # --no-nlm ablation: skip the denoising step
        denoised = stretched
    t2 = now()
    enhanced = _clahe.apply(denoised)
    t3 = now()
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=3)
    out = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    t4 = now()
    return out, ((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3)


# ------------------------------------------------------------------
# model stage interface.  The default is the classical-only baseline.
# ------------------------------------------------------------------
class ModelStage:
    name = 'classical_only'
    device = 'cpu'
    extra = ''          # free text copied into summary.csv (e.g. thread counts)

    def pre(self, bgr):          # BGR image -> whatever infer() wants
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def infer(self, x):          # network forward pass
        return x

    def post(self, y):           # -> uint8 gray image for the classical pipeline
        return y

    def sync(self):              # wait for the device (GPU) to finish
        pass


# ------------------------------------------------------------------
# frame source: reads one topic of a rosbag2.  Works for CompressedImage and Image.
# ------------------------------------------------------------------
def iter_bag(bag_path, topic):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_path, storage_id=''),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        sys.exit('Topic %s is not in the bag. Topics: %s' % (topic, ', '.join(types)))
    msg_type = get_message(types[topic])
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while reader.has_next():
        _, data, t_ns = reader.read_next()
        msg = deserialize_message(data, msg_type)
        if hasattr(msg, 'format'):                       # sensor_msgs/CompressedImage
            yield t_ns * 1e-9, ('jpeg', bytes(msg.data))
        else:                                            # sensor_msgs/Image
            yield t_ns * 1e-9, ('raw', msg.encoding, msg.height, msg.width, bytes(msg.data))


def decode(payload):
    if payload[0] == 'jpeg':
        return cv2.imdecode(np.frombuffer(payload[1], np.uint8), cv2.IMREAD_COLOR)
    _, enc, h, w, data = payload
    if enc == 'mono8':
        gray = np.frombuffer(data, np.uint8).reshape(h, w)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if enc in ('rgb8', 'bgr8'):
        arr = np.frombuffer(data, np.uint8).reshape(h, w, 3)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else arr
    return None


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------
def id_list(ids):
    return [] if ids is None else [int(x) for x in np.asarray(ids).flatten()]


def annotate(gray, corners, ids, label):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(img, corners, ids)
        text, color = '%s: DETECTED %s' % (label, id_list(ids)), (0, 255, 0)
    else:
        text, color = '%s: no marker' % label, (0, 0, 255)
    cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


ROW_COLS = [
    'bag', 'condition', 'model', 'device', 'run', 'frame', 'bag_time_s', 'warmup',
    'decode_ms', 'pre_ms', 'infer_ms', 'post_ms', 'model_ms',
    'stretch_ms', 'nlm_ms', 'clahe_ms', 'unsharp_ms', 'classical_ms',
    'detect_ms', 'sum_stages_ms', 'total_ms', 'unaccounted_ms',
    'n_markers', 'ids', 'detected_expected', 'wrong_id', 'raw_detected_expected',
    'mean_pixel_raw',
]
TIME_COLS = ['decode_ms', 'pre_ms', 'infer_ms', 'post_ms', 'model_ms',
             'stretch_ms', 'nlm_ms', 'clahe_ms', 'unsharp_ms', 'classical_ms',
             'detect_ms', 'total_ms']


# ------------------------------------------------------------------
# main loop
# ------------------------------------------------------------------
def process_frames(frames, stage, expected_id, no_marker, warmup, max_frames,
                   raw_detect, save_dir, save_every, tag, use_nlm=True, use_classical=True):
    """frames: iterable of (bag_time_s, payload).  Returns list of row dicts."""
    rows = []
    n_bad = 0
    t_first = None
    for idx, (t_s, payload) in enumerate(frames):
        if max_frames and idx >= max_frames:
            break
        if t_first is None:
            t_first = t_s

        # ---------------- timed region ----------------
        T0 = now()
        bgr = decode(payload)
        T1 = now()
        if bgr is None:
            n_bad += 1
            continue
        x = stage.pre(bgr)
        stage.sync()
        T2 = now()
        y = stage.infer(x)
        stage.sync()
        T3 = now()
        model_gray = stage.post(y)
        T4 = now()
        filtered, (c_stretch, c_nlm, c_clahe, c_unsharp) = run_classical_timed(model_gray, use_nlm, use_classical)
        T5 = now()
        corners, ids = detect_markers(filtered)
        T6 = now()
        # ------------------------------------------------

        found = id_list(ids)
        if no_marker:
            hit = 0
            wrong = int(len(found) > 0)
        else:
            hit = int(expected_id in found)
            wrong = int(any(i != expected_id for i in found))

        decode_ms = (T1 - T0) * 1e3
        pre_ms = (T2 - T1) * 1e3
        infer_ms = (T3 - T2) * 1e3
        post_ms = (T4 - T3) * 1e3
        classical_ms = c_stretch + c_nlm + c_clahe + c_unsharp
        detect_ms = (T6 - T5) * 1e3
        total_ms = (T6 - T0) * 1e3
        sum_stages = decode_ms + pre_ms + infer_ms + post_ms + classical_ms + detect_ms

        # untimed extras: raw-frame detection (optional) and brightness of the raw frame
        raw_gray = None
        raw_hit = -1
        raw_corners = raw_ids = None
        need_raw = raw_detect
        save_this = bool(save_dir) and (idx % max(1, save_every) == 0)
        if need_raw or save_this:
            raw_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            raw_corners, raw_ids = detect_markers(raw_gray)
            raw_hit = int(expected_id in id_list(raw_ids)) if not no_marker else int(len(id_list(raw_ids)) > 0)
        mean_px = float(bgr.mean())

        rows.append({
            'frame': idx, 'bag_time_s': round(t_s - t_first, 4), 'warmup': int(idx < warmup),
            'decode_ms': decode_ms, 'pre_ms': pre_ms, 'infer_ms': infer_ms, 'post_ms': post_ms,
            'model_ms': pre_ms + infer_ms + post_ms,
            'stretch_ms': c_stretch, 'nlm_ms': c_nlm, 'clahe_ms': c_clahe, 'unsharp_ms': c_unsharp,
            'classical_ms': classical_ms, 'detect_ms': detect_ms,
            'sum_stages_ms': sum_stages, 'total_ms': total_ms,
            'unaccounted_ms': total_ms - sum_stages,
            'n_markers': len(found), 'ids': ';'.join(str(i) for i in found),
            'detected_expected': hit, 'wrong_id': wrong, 'raw_detected_expected': raw_hit,
            'mean_pixel_raw': round(mean_px, 2),
        })

        if save_this:
            h, w = filtered.shape[:2]
            panels = [annotate(raw_gray[0:h, 0:w], raw_corners, raw_ids, 'RAW')]
            if not stage.name.startswith('classical_only'):
                mid_corners, mid_ids = detect_markers(model_gray)     # real detection on the model output alone
                panels.append(annotate(model_gray[0:h, 0:w], mid_corners, mid_ids, stage.name.upper() + ' (before classical)'))
            panels.append(annotate(filtered, corners, ids, tag))
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, '%s_f%05d.png' % (tag.replace(' ', '_'), idx)),
                        np.hstack(panels))

        if (idx + 1) % 200 == 0:
            print('  %d frames done...' % (idx + 1))
    if n_bad:
        print('WARNING: %d frames could not be decoded and were skipped' % n_bad)
    return rows


def pct(a, q):
    return float(np.percentile(a, q))


def summarize(rows, no_marker):
    use = [r for r in rows if not r['warmup']]
    if not use:
        sys.exit('No frames left after warm-up - lower --warmup or use a longer bag.')
    n = len(use)
    stats = {}
    for c in TIME_COLS:
        v = np.array([r[c] for r in use])
        stats[c] = (float(np.median(v)), float(v.mean()), pct(v, 95))
    out = {'n_frames': n}
    if no_marker:
        out['detection_rate'] = ''
    else:
        out['detection_rate'] = sum(r['detected_expected'] for r in use) / n
    out['wrong_id_frames'] = sum(r['wrong_id'] for r in use)
    out['false_pos_per_1000'] = 1000.0 * out['wrong_id_frames'] / n
    raw = [r['raw_detected_expected'] for r in use if r['raw_detected_expected'] >= 0]
    out['raw_detection_rate'] = (sum(raw) / len(raw)) if raw else ''
    out['max_unaccounted_ms'] = max(abs(r['unaccounted_ms']) for r in use)
    return stats, out


def print_summary(stage, args, stats, out):
    print('\n=== %s | %s | condition=%s | run %d | device=%s ===' %
          (stage.name, os.path.basename(os.path.normpath(args.bag)), args.condition, args.run, stage.device))
    print('Frames used (after %d warm-up): %d' % (args.warmup, out['n_frames']))
    if args.no_marker:
        print('No-marker bag: detections are all false positives.')
    else:
        print('Detection rate (id %d): %.1f%%' % (args.id, 100 * out['detection_rate']))
    if out['raw_detection_rate'] != '':
        print('Detection rate on RAW frames: %.1f%%' % (100 * out['raw_detection_rate']))
    print('Wrong-id frames: %d  (%.1f per 1000 frames)' % (out['wrong_id_frames'], out['false_pos_per_1000']))
    print('\n%-14s %9s %9s %9s' % ('stage (ms)', 'median', 'mean', 'p95'))
    for c in TIME_COLS:
        print('%-14s %9.2f %9.2f %9.2f' % (c, *stats[c]))
    print('\nLargest |total - sum of stages| on any frame: %.3f ms' % out['max_unaccounted_ms'])


def append_summary(path, stage, args, stats, out):
    cols = (['bag', 'condition', 'model', 'device', 'run', 'cv2_threads', 'extra', 'n_frames',
             'detection_rate', 'raw_detection_rate', 'wrong_id_frames', 'false_pos_per_1000']
            + ['%s_%s' % (c, s) for c in TIME_COLS for s in ('median', 'mean', 'p95')])
    row = {
        'bag': os.path.basename(os.path.normpath(args.bag)), 'condition': args.condition,
        'model': stage.name, 'device': stage.device, 'run': args.run,
        'cv2_threads': cv2.getNumThreads(), 'extra': stage.extra,
        'n_frames': out['n_frames'], 'detection_rate': out['detection_rate'],
        'raw_detection_rate': out['raw_detection_rate'],
        'wrong_id_frames': out['wrong_id_frames'], 'false_pos_per_1000': out['false_pos_per_1000'],
    }
    for c in TIME_COLS:
        row['%s_median' % c], row['%s_mean' % c], row['%s_p95' % c] = stats[c]
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)


def build_parser(description, default_device):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('bag', help='rosbag2 folder (the one containing metadata.yaml)')
    ap.add_argument('--condition', default='unknown', help='label for this bag, e.g. dark / dim / bright / uneven')
    ap.add_argument('--id', type=int, default=23, help='expected marker id (default 23)')
    ap.add_argument('--no-marker', action='store_true', help='bag has NO marker: every detection is a false positive')
    ap.add_argument('--topic', default='/image_raw/compressed')
    ap.add_argument('--run', type=int, default=1, help='repeat number, goes into the file name and CSV')
    ap.add_argument('--warmup', type=int, default=20, help='first N frames are flagged and excluded from the summary')
    ap.add_argument('--max-frames', type=int, default=0, help='stop after N frames (0 = whole bag)')
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default=default_device)
    ap.add_argument('--threads', type=int, default=0, help='fix OpenCV (and torch) thread count (0 = leave default)')
    ap.add_argument('--out-dir', default='results')
    ap.add_argument('--raw-detect', action='store_true', help='also run the detector on the raw frame (untimed) for a raw-vs-enhanced comparison')
    ap.add_argument('--no-nlm', action='store_true',
                    help='ABLATION: skip the Non-Local-Means denoising step (the model name gets a _nonlm suffix)')
    ap.add_argument('--no-classical', action='store_true',
                    help='ABLATION: skip ALL classical steps, detect directly on the model output (model-only; name gets _noclassical)')
    ap.add_argument('--save-dir', default=None, help='save annotated comparison PNGs here (do this in a separate run from the timing run)')
    ap.add_argument('--save-every', type=int, default=50, help='with --save-dir, save every Nth frame')
    return ap


def main(make_stage, description, default_device='auto', argv=None):
    """make_stage(device_arg, threads) -> ModelStage"""
    args = build_parser(description, default_device).parse_args(argv)
    if args.threads > 0:
        cv2.setNumThreads(args.threads)
    stage = make_stage(args.device, args.threads)
    if args.no_classical:
        stage.name = stage.name + '_noclassical'    # model-only; with classical_only this is the raw-frame baseline
    elif args.no_nlm:
        stage.name = stage.name + '_nonlm'     # keeps these runs apart from the full-pipeline runs
    os.makedirs(args.out_dir, exist_ok=True)
    bag_name = os.path.basename(os.path.normpath(args.bag))
    tag = '%s_%s_%s_run%d' % (stage.name, args.condition, bag_name, args.run)

    if args.save_dir:
        print('NOTE: --save-dir is on, so image saving/extra detection happens between frames. '
              'Use a separate run without it for the final timing numbers.')
    print('Running %s on %s (device=%s, cv2 threads=%d)...' % (stage.name, args.bag, stage.device, cv2.getNumThreads()))
    rows = process_frames(iter_bag(args.bag, args.topic), stage, args.id, args.no_marker,
                          args.warmup, args.max_frames, args.raw_detect,
                          args.save_dir, args.save_every, tag, use_nlm=not args.no_nlm, use_classical=not args.no_classical)
    if not rows:
        sys.exit('No frames processed - check the topic name with: ros2 bag info %s' % args.bag)

    for r in rows:
        r.update({'bag': bag_name, 'condition': args.condition, 'model': stage.name,
                  'device': stage.device, 'run': args.run})
    frame_csv = os.path.join(args.out_dir, tag + '.csv')
    with open(frame_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ROW_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (('%.4f' % v) if isinstance(v, float) and k.endswith('_ms') else v)
                        for k, v in r.items()})

    stats, out = summarize(rows, args.no_marker)
    print_summary(stage, args, stats, out)
    append_summary(os.path.join(args.out_dir, 'summary.csv'), stage, args, stats, out)
    print('\nPer-frame CSV: %s\nSummary row appended to: %s' % (frame_csv, os.path.join(args.out_dir, 'summary.csv')))