# Low-light ArUco detection with an adaptive enhancement pipeline

An adaptive image enhancement pipeline that keeps the standard OpenCV ArUco detector working in dim, very dark and unevenly shadowed scenes. Each frame gets only as much processing as it needs: a fast classical path when that's enough, and Zero-DCE++ plus denoising when it isn't.

Developed on a TurtleBot3 Burger with a downward-facing camera (NUS UROP, CDE2605). The algorithm itself only needs camera frames, so it works with any camera-based ArUco setup.

![Demo of the adaptive pipeline](docs/images/demo.gif)

## Results

Offline replay of recorded ROS 2 bags, marker ID 23 (DICT_4X4_50, 0.7 cm), laptop with an RTX 3060.

- **Very dark (~3-5 lux):** the classical stage alone detects the marker in **4.3%** of frames. Zero-DCE++ followed by the classical stage detects it in **68.5%**.
- **Dim and dark light:** the adaptive pipeline detects the marker in **100%** of frames at **14-15 ms** per frame, against about 140 ms for the heavy path alone (roughly **10x faster**).
- **Uneven shadow:** the detection fallback raises detection from 58.3% (brightness gate only) to **70.6%**.
- **In motion (1 and 2 cm/s):** the marker was detected on **every crossing**: 320 passes for the four initial pipelines and 80 for the adaptive one.

| Very dark | Uneven shadow |
|---|---|
| ![Very dark: raw frame (no marker) vs Zero-DCE++ plus classical (ID 23 detected)](docs/images/very_dark.png) | ![Uneven shadow: raw frame (no marker) vs Zero-DCE++ plus classical (ID 23 detected)](docs/images/uneven_shadows.png) |

Left of each image: raw frame, no marker found. Right: after Zero-DCE++ and the classical stage, marker 23 detected.

Of the three lightweight models compared, Zero-DCE++ was the only one with no severe failure: SCI dropped to 9.7% in very dark light, and MobileIE to 31.0% in uneven shadow.

## How it works

```mermaid
flowchart TD
    A[Camera frame] --> B[Brightness gate<br/>mean grey level over last 15 frames]
    B -->|below 24| H[Heavy path<br/>Zero-DCE++ → stretch → NLM → CLAHE → unsharp<br/>~140 ms]
    B -->|otherwise| L[Light path<br/>stretch → CLAHE → unsharp<br/>no model, no NLM, ~14 ms]
    L --> C{Target ID found?}
    C -->|no: retry| H
    C -->|yes| R[Detections]
    H --> R
```

- **Light path:** contrast stretch (1st-99th percentile), CLAHE (clip 1.8, 4x4 tiles) and unsharp mask (sigma 3, amount 1.5). In dim and dark light it is as accurate as the full pipeline at about a tenth of the cost.
- **Heavy path:** Zero-DCE++ brightens the frame, then the full classical stage runs, including Non-Local Means denoising (h=15, template 7, search 21). NLM is ~96% of the cost but is what makes very dark frames work.
- **Brightness gate:** averages the raw frame's mean grey level over 15 frames (0.5 s at 30 fps). Below 24 it switches to the heavy path, and only switches back above 26 (hysteresis 2).
- **Detection fallback:** a brightness gate can't see a shadow over the marker, because the frame as a whole is still bright. So if the light path misses the target ID, the heavy path is run on the same frame.

All stages feed an unchanged `cv2.aruco` detector with tuned parameters (see [`lowlight_aruco/config.yaml`](lowlight_aruco/config.yaml)).

## Quickstart (any camera, no ROS)

```bash
git clone <this repo> && cd <repo>
pip install -r requirements.txt
```

```python
import cv2
from lowlight_aruco import AdaptivePipeline

pipe = AdaptivePipeline()                 # loads lowlight_aruco/config.yaml and Zero-DCE++
cap = cv2.VideoCapture(0)                 # webcam, or a video file path
while True:
    ok, frame = cap.read()                # BGR frame
    if not ok:
        break
    result = pipe.process(frame)
    print(result.path, result.ids)        # 'light' / 'heavy' / 'fallback', detected IDs
    # result.enhanced is the greyscale image the detector ran on, result.corners the marker corners
```

Ready-made scripts:

```bash
python3 examples/run_on_video.py my_video.mp4 --out annotated.mp4   # prints detection rate, paths taken, timing
python3 examples/webcam_demo.py                                     # live side-by-side view
```

Keep one `AdaptivePipeline` per camera stream, since the brightness gate remembers the last 15 frames. Pass `device='cpu'` or `'cuda'` to choose where Zero-DCE++ runs (the default is `auto`).

## Using it with ROS 2

Tested setup: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12. The Python env must use the same Python version as ROS (3.12 for Jazzy), otherwise `rclpy` won't import.

```bash
source /opt/ros/jazzy/setup.bash
pip install -r requirements.txt          # inside a venv/conda env on Python 3.12
python3 ros2/adaptive_filter_node.py --ros-args -p device:=cuda
```

The node subscribes to `/image_raw/compressed` (or `/image_raw` with `-p use_raw:=true`) and publishes `~/enhanced`, `~/ids` and `~/path`. The image subscription uses **BEST_EFFORT QoS with depth 1**, so only the newest frame is processed. With RELIABLE and depth 10, frames queued up whenever processing lagged, and the robot reported markers it had already driven past.

`ros2/` also contains the marker-search action server used during development: it starts and stops processing on request, drives the robot forward, and stops when it sees a given marker ID. It needs the `filter_interfaces` package (build it with `colcon build` in your workspace). Note that it still runs the earlier fixed Zero-DCE++ + classical pipeline, not the adaptive one.

> The ROS 2 node in `ros2/adaptive_filter_node.py` is new and has **not been run on ROS yet**. See [Testing status](#testing-status).

## Integrating it into your robot (e.g. CDE3310)

The algorithm itself doesn't need changes. Only these values are specific to the setup and live in [`lowlight_aruco/config.yaml`](lowlight_aruco/config.yaml):

| Setting | Value used | When to change it |
|---|---|---|
| `gate.threshold` | 24 | Always check it for your camera. It depends on exposure (fixed at 10 ms here). |
| `gate.hysteresis` | 2 | Usually fine as is. |
| `target_id` | 23 | Set to the marker you're looking for. The fallback retries until it sees this ID. |
| `aruco.params` | tuned for 0.7 cm markers in low light | If your markers are much bigger or further away, start from these and re-test. |

**Picking the threshold:**
1. Fix your camera's exposure (auto exposure changes brightness from frame to frame, which defeats the gate).
2. Record a short clip in the darkest light where the light path still works, and one where it doesn't.
3. Run `examples/run_on_video.py --out annotated.mp4` on both. The overlay shows the smoothed brightness.
4. Put the threshold in the gap between the two clips. In the report the gap was narrow: very dark never went above 22.9, dark never went below 24.2.

If you have ROS bags, `experiments/static/bag_features.py` writes the per-frame brightness to a CSV.

<!-- TODO: setup photos, e.g. docs/images/turtlebot_setup.jpg and docs/images/camera_mount.jpg -->
Test setup: IMX219 camera mounted under a TurtleBot3 Burger, facing the floor, with a Raspberry Pi 4 streaming frames to a laptop over ROS 2.

## Reproducing the experiments

[`experiments/`](experiments/) has the benchmark scripts and the per-frame CSVs behind every number in the report.

- `experiments/static/`: robot held still over the marker, 4 lighting conditions (dim, dark, very dark, uneven shadow). Includes the model comparison (classical only, and Zero-DCE++, SCI or MobileIE plus classical), the no-NLM and model-only ablations (`--no-nlm`, `--no-classical`), and the adaptive pipeline (`bench_adaptive.py`). Results are in `results/`, `results_adaptive/` (gate only) and `results_adaptive_fb/` (gate with fallback).
- `experiments/dynamic/`: robot driven over the marker about 20 times per bag, at 1 and 2 cm/s, in dim and dark light. Results are scored per pass, in `results_dyn/` and `results_dyn_adaptive/`.
- `experiments/old_ros_nodes/`: the original per-model ROS 2 nodes from before the adaptive pipeline.

Each `summary*.csv` has one row per run. The scripts read ROS 2 bags directly, so ROS must be sourced:

```bash
python3 experiments/static/bench_zerodce.py <bag> --condition vdark --device cuda
python3 experiments/static/bench_adaptive.py <bag> --condition uneven --device cuda
python3 experiments/dynamic/bench_dyn_adaptive.py <bag> --condition dark --device cuda
```

<!-- TODO: link to the bags (GitHub Release or Drive). Bags are not stored in git. -->

## Known limitations

- **The speed advantage is lost in motion.** When driving, most frames don't contain a marker, so the light path misses and the fallback runs the heavy path on 91-95% of frames (about 145-150 ms each). When the marker *is* in view, the light path mostly catches it. Future fix: only retry on frames where a marker is expected.
- The threshold of 24 is tied to a 10 ms exposure and sits only 0.2 below the darkest "dark" frame. It was chosen and evaluated on the same recordings.
- Latencies are offline, on a laptop with an RTX 3060. They don't include WiFi transfer from the robot, and they would differ on a Raspberry Pi.
- Each lighting condition was recorded once, with one camera, one marker size (0.7 cm) and one floor surface. Differences of a few percentage points between pipelines may not be significant.
- Without NLM the light path returns more wrong-ID detections (up to ~34 per 1,000 frames in dark light). These are other IDs, not false detections of the target ID, and false detections of the target were not measured.
- On the TurtleBot3 the marker is fully visible for only about 15 frames at 1 cm/s. That is a limit of the camera mounting, not of the algorithm.

## Testing status

| Part | Status |
|---|---|
| `lowlight_aruco` package | Checked on macOS against the original benchmark code: the classical stage, Zero-DCE++ output and the path/IDs for every frame match exactly on synthetic test frames. Not yet re-run on the recorded bags. |
| `examples/run_on_video.py` | Run on a synthetic test video. |
| `examples/webcam_demo.py` | Not run yet. |
| `ros2/adaptive_filter_node.py` | Not run yet (needs Ubuntu + ROS 2). |
| `ros2/marker_search_action_server.py`, `examples/demo_viewer.py`, `experiments/` | Run on the robot / bags during the project. Only file paths changed in this restructure. |

## Acknowledgements and credits

Thanks to my supervisor and the NUS UROP programme. <!-- TODO: supervisor name -->

Model credits: Zero-DCE++ (Li, Guo and Loy, TPAMI 2021), SCI (Ma et al., CVPR 2022) and MobileIE (Yan et al., ICCV 2025). Their code and weights are vendored with attribution. Licenses and citations are in [`third_party/ATTRIBUTION.md`](third_party/ATTRIBUTION.md).

## License

Third-party models keep their own licenses (see [`third_party/ATTRIBUTION.md`](third_party/ATTRIBUTION.md)). **Zero-DCE++ is CC BY-NC 4.0 (non-commercial only)**, so the full pipeline can't be used commercially.
