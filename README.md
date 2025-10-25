# Mission Control & Ground Station Skeleton

This repository provides an implementation skeleton for a modular drone mission
stack that sits alongside iNav. It is intentionally light on hardware-specific
behaviour so that future work can focus on integrating real perception,
planning, and safety logic. The layout mirrors the design notes supplied in the
project brief:

```
drone/
  mission_control/        # Raspberry Pi companion computer logic
  ground_station/         # GPU-heavy perception and high-level guidance
tools/                    # Supporting notebooks and utilities
```

Key ideas behind this scaffold:

- **Clear seams** between perception, control, safety, and comms so each area
  can evolve independently.
- **Pure-Python abstractions** with minimal dependencies, keeping initial
  bring-up simple while documenting concrete MSP message identifiers and data
  expectations.
- **Test hooks** via stub transports and simulated MSP endpoints so unit and
  scenario tests have a home from day one.

Refer to the inline docstrings throughout `drone/mission_control` for details on
how individual components are expected to expand.

## Optical Flow Data Capture & Benchmarking

1. **Record a dataset**  
   ```
   python tools/record_dataset.py \
       --output datasets/run_20251020 \
       --camera 0 \
       --resolution 640x480 \
       --hz 60 \
       --duration 120 \
       --msp-port COM5 \
       --baud 115200 \
       --tof \
       --tof-quality-threshold 0.2
   ```
   - Adjust `--camera` (or use a path), `--msp-port`, and other flags for your hardware.
   - Use `--metadata-only` once to create a configuration stub without recording.

2. **Downsample for alternate rates (optional)**  
   ```
   python tools/resample_dataset.py \
       --input datasets/run_20251020 \
       --output datasets/run_20251020_30hz \
       --hz 30
   ```

3. **Benchmark optical flow variants**  
   ```
   python tools/benchmark_flow.py \
       --dataset datasets/run_20251020 \
       --csv results/run_20251020.csv
   ```
   - Omit `--csv` to skip per-frame logging.
   - Limit runs with `--variants baseline roi rot_rectified` or `--max-frames 600`.
   - Add `--no-video` for timing-only dry runs.

Each dataset contains `metadata.json`, `telemetry.jsonl`, and `video.mp4`. The benchmarking script replays telemetry and frames through the configured Farneback variants so you can compare velocity estimates, quality metrics, and runtime side by side.

## Live Streaming Pipeline

The repository now exposes an explicit split between the **transmitter** (drone companion) and **receiver** (ground station) to keep the streaming path easy to navigate.

1. **Capture locally on the drone companion**
   ```bash
   scripts/run_transmitter.sh --camera 0 --resolution 640x480 --hz 30 \
       --encoding jpeg --jpeg-quality 95 \
       --msp-port /dev/serial0 --baud 115200 \
       --camera-calibration configs/rpi_cam_calibration.json \
       --auto-exposure false --exposure 0.01 --auto-white-balance false --white-balance-temp 5000
   ```
   - Defaults to **local recording only**; each run writes `video.mp4`, `telemetry.jsonl`, and `metadata.json` under `/home/serveradmin/captures/<timestamp>_<session>/`.
   - When no uplink flags are provided the transmitter targets `192.168.178.141`; override with `--target-host` if the ground station lives elsewhere.
   - The launcher bootstraps `.venv` with `uv venv` and installs `transmitter/requirements.txt` automatically before every run, making it safe to invoke from systemd.
   - A Raspberry Pi friendly default pipeline is injected automatically (`libcamerasrc ! video/x-raw,width=640,height=480,framerate=30/1,format=RGB ! videoconvert ! video/x-raw,format=BGR ! appsink`); supply your own via `--camera-pipeline` if it needs tweaking.
   - Metadata captures the applied camera controls, calibration, and target cadence so the folder can be copied straight into the optical-flow tooling.

2. **(Optional) Stream live to the ground station**
   - Start the receiver on the ground (pick protocol to match the uplink):
     ```bash
     python receiver/receive.py --listen-host 0.0.0.0 --listen-port 8765 \
         --output-dir ground_runs --protocol udp
     ```
     - Creates a timestamped directory per connection with `metadata.json`, `telemetry.jsonl`, `video.mp4`, and matching frame assets.
     - Use `--max-sessions N` to stop automatically after serving `N` connections; `--video-codec` selects the muxer. Drop `--protocol udp` to remain on TCP.
   - Enable uplink on the drone (UDP by default):
     ```bash
     scripts/run_transmitter.sh --uplink \
         --target-host <ground-ip> --target-port 8765 --uplink-protocol udp \
         --camera 0 --resolution 640x480 --hz 30 --encoding jpeg --jpeg-quality 85
     ```
     - UDP keeps latency low; large frames that exceed a single datagram are skipped (switch to TCP with `--uplink-protocol tcp` if you need lossless PNG uplink).
     - Local recording remains active even while streaming so you can retrieve the original dataset later.

Both scripts rely only on Python's standard library plus `opencv-python`, which is already required for the existing mission-control tooling. The uplink path uses newline-delimited JSON; swapping in a different ground-station service or protocol is straightforward.

### Preparing Optical-Flow Datasets

- Supply a JSON file via `--camera-calibration` containing intrinsic/extrinsic parameters so the receiver embeds them directly in `metadata.json`.
- Use the camera control flags (`--auto-exposure/--exposure/--gain/--auto-white-balance/--white-balance-temp/--saturation`) to lock the sensor before capture and guarantee consistent illumination for flow.
- Switch to `--encoding png` when you need lossless frames; otherwise keep `--encoding jpeg --jpeg-quality 95-100` for a balance between bandwidth and detail.
- Each receiver session now records `telemetry.jsonl`, `video.mp4`, `frames/`, and a rich `metadata.json` mirroring the dataset layout expected by the optical-flow tooling, including `target_hz`, capture offsets, calibration, and camera property readbacks.
- Add `--verbose` when launching the transmitter to log MSP connection attempts, camera properties, and periodic telemetry samples for debugging.

### Deployment Notes

- Use `scripts/run_transmitter.sh` as the `ExecStart` target in your systemd unit (e.g. `/etc/systemd/system/onboard-cpu.service`). The helper script:
  1. Creates `.venv` with `uv venv` if missing.
  2. Runs `uv pip install --no-build --index-url https://www.piwheels.org/simple --extra-index-url https://pypi.org/simple ... -r transmitter/requirements.txt` so dependencies stay current while pulling pre-built wheels (avoids compiling on the Pi Zero 2).
  3. Launches `transmitter/transmit.py` with any CLI arguments you append to the unit.
- Ensure the host has the `uv` binary preinstalled (e.g. `pipx install uv`) since the launcher relies on it.
- The script also pre-creates `/home/serveradmin/captures` to keep datasets in a predictable location for retrieval.
- To locate the correct camera or craft a compatible pipeline:
  1. Run `libcamera-hello --list-cameras` to enumerate sensors recognised by the Pi stack.
  2. Dry-run your pipeline with `rpicam-vid -n -t 5000 --width 640 --height 480 --framerate 30 --codec libav --libav-format mpegts -o /dev/null`.
  3. Translate the working command into a GStreamer pipeline for OpenCV, e.g. `libcamerasrc ! video/x-raw,width=640,height=480,framerate=30/1 ! videoconvert ! appsink`, then feed it to `--camera-pipeline` (plus `--camera-backend gstreamer`).

### Ansible Automation

- Use `ansible/deploy.yml` to provision the Pi, clone/update the repo, install `uv`, ensure the capture directory exists, and run the entrypoint script. Override variables as needed, for example:
  ```bash
  ansible-playbook ansible/deploy.yml \
      -e repo_path=/srv/onboard-cpu.git \
      -e work_tree=/opt/onboard-cpu \
      -e uv_version=0.9.5 \
      -e entrypoint_args_list="[\"--uplink\",\"--target-host\",\"192.168.178.188\"]"
  ```
- Change the runtime behaviour by editing `scripts/entrypoint.sh` (default: launches `scripts/run_transmitter.sh`) or by passing arguments via `entrypoint_args_list`.
- The playbook marks both scripts executable and relies on PiWheels with `uv pip install --no-build`, so no native compilation happens on the Pi Zero 2.

### Fast Prototype (rpicam-vid → ffmpeg)

- For a quick video-only stream that mirrors the working systemd service, use:
  ```bash
  scripts/run_rpicam_stream.sh [target_ip] [target_port]
  ```
  - Defaults: `TARGET_IP=192.168.178.141`, `TARGET_PORT=5000`, `WIDTH=1280`, `HEIGHT=720`, `FPS=30`.
  - Override parameters via environment variables (same names as the systemd unit) or CLI arguments for the IP/port.
  - Logs land in `logs/rpicam_stream.log`; combine with `tail -f` for live diagnostics.

### Transmitter Logs

- Use the helper below to stream the most recent transmitter output:
  ```bash
  scripts/show_transmitter_logs.sh
  ```
  - Requires at least one transmitter launch (the log lives at `logs/transmitter.log`).
  - Combine with tools like `grep` or `less` if you need to filter historical runs.
