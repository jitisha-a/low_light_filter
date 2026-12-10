"""Classical enhancement stage (report Algorithm 1) and the tuned ArUco detector.

Same operations and parameters as experiments/static/bench_common.py, without the timers.
"""
import cv2
import numpy as np

_clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))


def classical_stage(gray_u8, use_nlm=True):
    """Contrast stretch -> NLM (optional) -> CLAHE -> unsharp mask. Input and output: 8-bit greyscale."""
    gray_f = gray_u8.astype(np.float32)
    p_low, p_high = np.percentile(gray_f, [1, 99])
    if p_high - p_low < 1e-3:
        p_high = p_low + 1e-3
    stretched = np.clip((gray_f - p_low) / (p_high - p_low) * 255.0, 0, 255).astype(np.uint8)
    if use_nlm:
        denoised = cv2.fastNlMeansDenoising(stretched, h=15, templateWindowSize=7, searchWindowSize=21)
    else:  # light path skips NLM
        denoised = stretched
    enhanced = _clahe.apply(denoised)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=3)
    return cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)


class ArucoDetector:
    """cv2.aruco detector with the tuned parameters. Works on OpenCV < 4.7 and >= 4.7."""

    def __init__(self, dictionary='DICT_4X4_50', params=None):
        dict_id = getattr(cv2.aruco, dictionary)
        try:
            self.dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
        except AttributeError:
            self.dictionary = cv2.aruco.Dictionary_get(dict_id)
        try:
            self.params = cv2.aruco.DetectorParameters()
        except AttributeError:
            self.params = cv2.aruco.DetectorParameters_create()
        for name, value in (params or {}).items():
            setattr(self.params, name, value)
        if hasattr(cv2.aruco, 'ArucoDetector'):
            self._det = cv2.aruco.ArucoDetector(self.dictionary, self.params)
        else:
            self._det = None

    def detect(self, gray):
        """Returns (corners, ids) like cv2.aruco.detectMarkers. ids is None when nothing is found."""
        if self._det is not None:
            corners, ids, _ = self._det.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        return corners, ids


def id_list(ids):
    return [] if ids is None else [int(x) for x in np.asarray(ids).flatten()]
