# Adaptive Low-Light Enhancement for ArUco Marker Detection

An adaptive image enhancement pipeline that maintains reliable ArUco marker detection in dim, very dark and unevenly shadowed conditions. It runs in front of the standard OpenCV detector, so existing detection, pose estimation and navigation code can be reused unchanged, and it requires no model training.

Each frame receives only the processing it needs: a fast classical path handles most frames, and a learned enhancement model (Zero-DCE++) with denoising is applied only when the scene is too dark or the marker is missed.

Developed as part of an NUS Undergraduate Research Opportunities Programme (UROP) project and deployed on a TurtleBot3 using ROS 2. The core pipeline is a standalone Python package, so it can also be used with any camera, independently of ROS.

![Adaptive pipeline detecting a marker on a moving TurtleBot3](docs/images/demo.gif)

## Key Contributions

- **Detection-based evaluation:** three lightweight enhancement models (Zero-DCE++, SCI and MobileIE) were benchmarked on ArUco detection rate, wrong-ID rate and latency, rather than on image quality, across four lighting conditions using identical replayed camera data.
- **Classical and learned enhancement combined:** in very dark light, classical enhancement alone detected the marker in 4.3% of frames and the best model alone in 26.9%, while the combined pipeline reached 68.5%.
- **Profiling-led design:** Non-Local Means denoising accounted for 96–97% of processing time but was only required in the darkest and shadowed conditions, which motivated routing each frame to the processing it needs.
- **Failure analysis:** SCI's poor performance in very dark light (9.7%) was traced to its Retinex-based division, which amplifies sensor noise when the estimated illumination approaches zero.
- **Robot integration:** the pipeline was integrated on a TurtleBot3 over ROS 2, where a QoS misconfiguration causing stale-frame backlog and detections of already-passed markers was identified and resolved.

## How it works

The pipeline routes each frame through one of two processing paths:

- **Fast path (~14 ms/frame):** classical enhancement only, consisting of percentile contrast stretching, CLAHE and unsharp masking. Sufficient for dim and dark scenes.
- **Full path (~140 ms/frame):** Zero-DCE++ brightens the frame, followed by the classical stage with Non-Local Means denoising. Required for very dark scenes, at roughly ten times the cost.

Routing is determined by two checks:

1. **Brightness gate:** if the mean brightness over the last 15 frames (0.5 s) falls below a threshold, the frame is sent directly to the full path. A hysteresis margin prevents rapid switching near the threshold.
2. **Detection fallback:** otherwise the fast path runs first. If it does not detect the target marker, for example because a local shadow covers it, the same frame is reprocessed through the full path.

![Uneven shadow over part of the marker, recovered by the detection fallback](docs/images/uneven_shadows.png)

```mermaid
flowchart LR
    A[Camera frame] --> B{Brightness<br/>< 24?}
    B -->|yes| H[Full path<br/>Zero-DCE++ + denoising<br/>~140 ms]
    B -->|no| L[Fast path<br/>classical only<br/>~14 ms]
    L --> C{Marker<br/>found?}
    C -->|no| H
    C -->|yes| R[Detections]
    H --> R
```

The enhanced frame is passed to the unchanged `cv2.aruco` detector with tuned parameters (see [`lowlight_aruco/config.yaml`](lowlight_aruco/config.yaml)).

## Results

**In very dark conditions, the marker was detected in 68.5% of frames, compared with 4.3% using classical image enhancement alone. In dim and dark conditions, the adaptive pipeline detected the marker in 100% of frames at ~14 ms per frame, about 10× faster than running the full enhancement (Zero-DCE++ with denoising) on every frame (~140 ms).**

![Very dark frame (3–5 lux): raw camera input (left) and enhanced output with the marker detected (right)](docs/images/very_dark.png)

Detection rate (% of frames), static recordings:

| Lighting | Classical only | Full path on every frame | **Adaptive pipeline** | Adaptive latency |
|---|---|---|---|---|
| Dim (15–20 lux) | 94.5 | 97.9 | **100.0** | **13.7 ms** (vs 141.5) |
| Dark (5–15 lux) | 98.9 | 97.3 | **100.0** | **15.0 ms** (vs 142.2) |
| Very dark (3–5 lux) | 4.3 | 68.5 | **68.5** | 138.6 ms (full path) |
| Uneven shadow | 59.2 | 70.2 | **70.6** | 73.3 ms (vs 139.0) |

In dynamic tests at 1 and 2 cm/s, the marker was detected on all 80 passes.

<details>
<summary>Model selection: Zero-DCE++ vs SCI vs MobileIE</summary>

Detection rate (%), each model followed by the classical stage:

| Lighting | Zero-DCE++ | SCI | MobileIE |
|---|---|---|---|
| Dim | 97.9 | 79.6 | **98.8** |
| Dark | **97.3** | 91.0 | 94.1 |
| Very dark | **68.5** | 9.7 | 55.3 |
| Uneven shadow | **70.2** | 66.2 | 31.0 |

Zero-DCE++ was selected as the only model that remained robust across all four conditions. SCI degraded sharply in very dark light, where its Retinex-based division amplifies sensor noise, and MobileIE under uneven shadow.
</details>

*All results from offline replay of recorded ROS 2 bags on a laptop with an RTX 3060 GPU. Full methodology in the [report](docs/report.pdf).*

## Quickstart (any camera, no ROS)

```bash
git clone https://github.com/jitisha-a/low_light_filter.git
cd low_light_filter
pip install -r requirements.txt
```

```python
import cv2
from lowlight_aruco import AdaptivePipeline

pipe = AdaptivePipeline()                 # loads lowlight_aruco/config.yaml and Zero-DCE++
cap = cv2.VideoCapture(0)                 # webcam index, or a video file path

while True:
    ok, frame = cap.read()                # BGR frame
    if not ok:
        break
    result = pipe.process(frame)
    print(result.path, result.ids)        # path taken ('light' = fast, 'heavy' = full, 'fallback'), detected IDs
    # result.enhanced: the greyscale image passed to the detector
    # result.corners: the detected marker corners
```

Ready-made scripts:

```bash
python3 examples/run_on_video.py my_video.mp4 --out annotated.mp4   # detection rate, paths taken and timing
python3 examples/webcam_demo.py                                     # live side-by-side view
```

Use one `AdaptivePipeline` instance per camera stream, since the brightness gate keeps a history of the last 15 frames. Pass `device='cpu'` or `device='cuda'` to choose where Zero-DCE++ runs (default: `auto`).

## Using it with ROS 2

Tested setup: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12. The Python environment must use the same Python version as ROS (3.12 for Jazzy), otherwise `rclpy` will not import.

```bash
source /opt/ros/jazzy/setup.bash
pip install -r requirements.txt          # inside a venv or conda env on Python 3.12
python3 ros2/adaptive_filter_node.py --ros-args -p device:=cuda
```

The node subscribes to `/image_raw/compressed` (or `/image_raw` with `-p use_raw:=true`) and publishes `~/enhanced`, `~/ids` and `~/path`. The image subscription uses **BEST_EFFORT QoS with depth 1**, so only the newest frame is processed. With RELIABLE QoS and depth 10, frames queued whenever processing lagged, and the robot reported markers it had already passed.

`ros2/` also contains the marker-search action server used during development. It starts and stops processing on request, drives the robot forward, and stops on a given marker ID. It requires the `filter_interfaces` package (build it with `colcon build` in your workspace). It currently runs the earlier fixed Zero-DCE++ + classical pipeline rather than the adaptive one.

> `ros2/adaptive_filter_node.py` wraps the same `lowlight_aruco` package used in the experiments. The ROS 2 wrapper itself has not yet been run on hardware.

## Integrating it into your robot

The algorithm itself does not need to change. Only the following values are specific to the setup, and they live in [`lowlight_aruco/config.yaml`](lowlight_aruco/config.yaml):

| Setting | Value used | When to change it |
|---|---|---|
| `gate.threshold` | 24 | Always verify for your camera. It depends on exposure (fixed at 10 ms in this project). |
| `gate.hysteresis` | 2 | Usually fine as is. |
| `target_id` | 23 | Set to the marker you are looking for. The detection fallback triggers when this ID is not found. |
| `aruco.params` | Tuned for 0.7 cm markers in low light | Re-test if your markers are much larger or further from the camera. |

**Choosing the brightness threshold:**
1. Fix the camera's exposure. Auto exposure changes brightness from frame to frame, which defeats the gate.
2. Record a short clip in the darkest light where the fast path still works, and one where it does not.
3. Run `examples/run_on_video.py --out annotated.mp4` on both. The overlay shows the smoothed brightness.
4. Set the threshold in the gap between the two clips. In this project the gap was narrow: the very dark recording never exceeded 22.9, and the dark recording never fell below 24.2.

If you have ROS bags, `experiments/static/bag_features.py` writes per-frame brightness to a CSV.

![TurtleBot3 test setup with the downward-facing camera](docs/images/turtlebot_setup.jpg)

Test setup: IMX219 camera mounted under a TurtleBot3 Burger facing the floor, with a Raspberry Pi 4 streaming frames to a laptop over ROS 2.

## Reproducing the experiments

[`experiments/`](experiments/) contains the benchmark scripts and the per-frame CSVs behind every number in the report.

- `experiments/static/`: robot held stationary over the marker in four lighting conditions (dim, dark, very dark, uneven shadow). Includes the model comparison (classical only, and Zero-DCE++, SCI or MobileIE followed by the classical stage), the no-NLM and model-only ablations (`--no-nlm`, `--no-classical`), and the adaptive pipeline (`bench_adaptive.py`). Results are in `results/`, `results_adaptive/` (brightness gate only) and `results_adaptive_fb/` (with detection fallback).
- `experiments/dynamic/`: robot driven over the marker about 20 times per recording, at 1 and 2 cm/s, in dim and dark light. Results are scored per pass, in `results_dyn/` and `results_dyn_adaptive/`.
- `experiments/old_ros_nodes/`: the original per-model ROS 2 nodes from before the adaptive pipeline.

Each `summary*.csv` contains one row per run. The scripts read ROS 2 bags directly, so ROS must be sourced:

```bash
python3 experiments/static/bench_zerodce.py <bag> --condition vdark --device cuda
python3 experiments/static/bench_adaptive.py <bag> --condition uneven --device cuda
python3 experiments/dynamic/bench_dyn_adaptive.py <bag> --condition dark --device cuda
```

<!-- TODO: link to the recorded bags (GitHub Release or Drive). Bags are not stored in git. -->

## Known limitations

- **The speed advantage does not yet carry over to motion.** The detection fallback reruns any frame in which the fast path does not find the target marker. When the robot is driving, most frames show only the floor, so the fallback reruns nearly all of them (91–95%) through the full path, bringing the average back to ~145–150 ms per frame. When the marker is in view, the fast path usually detects it on its own. A planned improvement is to retry only when a marker may be present, for example when a marker-like shape is found but not decoded.
- The brightness threshold of 24 is tied to a 10 ms exposure and sits only 0.2 below the darkest frame of the dark recording. It was chosen and evaluated on the same recordings.
- Latencies were measured offline on a laptop with an RTX 3060 GPU. They exclude network transfer from the robot and would differ on other hardware, such as a Raspberry Pi.
- Each lighting condition was recorded once, with one camera, one marker size (0.7 cm) and one floor surface. Differences of a few percentage points between pipelines may not be significant.
- Without denoising, the fast path returns more wrong-ID detections (up to ~34 per 1,000 frames in dark light). These are other marker IDs, not false detections of the target; false detections of the target were not measured.
- On the TurtleBot3 setup, the marker is fully visible for only about 15 frames at 1 cm/s. This is a limit of the camera mounting, not of the algorithm.

## Credits

Developed as part of the NUS Undergraduate Research Opportunities Programme (UROP).

Enhancement models: Zero-DCE++ (Li, Guo and Loy, TPAMI 2021), SCI (Ma et al., CVPR 2022) and MobileIE (Yan et al., ICCV 2025). Their code and weights are included with attribution; licenses and citations are in [`third_party/ATTRIBUTION.md`](third_party/ATTRIBUTION.md).

**Note:** Zero-DCE++ is licensed under CC BY-NC 4.0 (non-commercial use only), so the full pipeline cannot be used commercially.
