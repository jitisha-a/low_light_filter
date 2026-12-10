#!/usr/bin/env python3
"""Live demo on any webcam: raw frame on the left, pipeline output on the right. Press q to quit.

    python3 examples/webcam_demo.py [--camera 0]
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from lowlight_aruco import AdaptivePipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--config', default=None)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit('Could not open camera %d' % args.camera)
    pipe = AdaptivePipeline(args.config, device=args.device)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = pipe.process(frame)
        out = cv2.cvtColor(r.enhanced, cv2.COLOR_GRAY2BGR)
        if r.found:
            cv2.aruco.drawDetectedMarkers(out, r.corners, np.array(r.ids).reshape(-1, 1))
        cv2.putText(out, '%s  brightness %.1f' % (r.path.upper(), r.brightness), (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        raw = frame[:out.shape[0], :out.shape[1]]  # heavy path output is cropped to a multiple of 12 px
        cv2.imshow('raw | lowlight_aruco', np.hstack([raw, out]))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
