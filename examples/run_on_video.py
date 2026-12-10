#!/usr/bin/env python3
"""Run the adaptive pipeline on a video file and print a short summary.

    python3 examples/run_on_video.py my_video.mp4 [--show] [--out annotated.mp4]
"""
import argparse
import collections
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from lowlight_aruco import AdaptivePipeline  # noqa: E402


def draw(result):
    img = cv2.cvtColor(result.enhanced, cv2.COLOR_GRAY2BGR)
    if result.found:
        cv2.aruco.drawDetectedMarkers(img, result.corners)
    text = '%s | brightness %.1f | ids %s' % (result.path.upper(), result.brightness, result.ids or '-')
    cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if result.found else (0, 0, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--config', default=None, help='path to a config.yaml (default: lowlight_aruco/config.yaml)')
    ap.add_argument('--device', default=None, help='auto | cpu | cuda (overrides config)')
    ap.add_argument('--show', action='store_true', help='show the annotated output while running')
    ap.add_argument('--out', default=None, help='save the annotated output to this video file')
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit('Could not open %s' % args.video)
    pipe = AdaptivePipeline(args.config, device=args.device)
    writer = None
    n, hits, paths, times = 0, 0, collections.Counter(), []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        r = pipe.process(frame)
        times.append((time.perf_counter() - t0) * 1e3)
        n += 1
        hits += int(pipe.target_id in r.ids)
        paths[r.path] += 1
        if args.show or args.out:
            img = draw(r)
            # heavy-path output is cropped to a multiple of 12 px; pad back so every frame has the input size
            img = cv2.copyMakeBorder(img, 0, frame.shape[0] - img.shape[0], 0, frame.shape[1] - img.shape[1],
                                     cv2.BORDER_CONSTANT, value=0)
            if args.out and writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (img.shape[1], img.shape[0]))
            if writer is not None:
                writer.write(img)
            if args.show:
                cv2.imshow('lowlight_aruco', img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if not n:
        sys.exit('No frames read.')
    times.sort()
    print('Frames: %d' % n)
    print('Target id %d detected in %.1f%% of frames' % (pipe.target_id, 100.0 * hits / n))
    print('Paths: ' + ', '.join('%s %.1f%%' % (p, 100.0 * c / n) for p, c in paths.most_common()))
    print('Time per frame: median %.1f ms, mean %.1f ms' % (times[n // 2], sum(times) / n))


if __name__ == '__main__':
    main()
