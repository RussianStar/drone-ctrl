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
      --msp-baud 115200 \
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

4. **Run custom flow experiments**  
   ```
   python tools/run_flow_experiments.py \
       --datasets datasets/run_20251020 other_runs/day_02 \
       --experiments baseline roi rot_rectified \
       --max-frames 600
   ```
   - Generates `flow_experiments_<timestamp>/` under each dataset (or within the provided `--output` hierarchy) with `summary_*.json` and per-experiment JSONL logs that capture body-frame `vx/vy` plus any estimator-specific metrics.
   - Supply multiple folders to compare variants across recordings in one run; timings and statistics are aggregated into the optional `--results-csv`.
   - Export the default experiment definitions with `--dump-default-config experiments.json`, edit the parameters, then reload with `--config experiments.json`.
   - Every experiment prints its wall-clock runtime and mean time per frame so you can gauge throughput alongside the velocity quality.

Each dataset contains `metadata.json`, `telemetry.jsonl`, and `video.mp4`. The benchmarking script replays telemetry and frames through the configured Farneback variants so you can compare velocity estimates, quality metrics, and runtime side by side.

## Raspberry Pi Hardware Encoder Check

Use the MSP telemetry logger to drive the Pi Zero 2 W hardware encoder and persist everything in a timestamped capture folder:

```bash
python drone/mission_control/examples/msp_telemetry_logger.py \
    --port /dev/serial0 --baud 115200 \
    --main-size 1920x1080 --lores-size 640x480 \
    --fps 30 --main-bitrate 8000000 --lores-bitrate 2000000 \
    --tag hangar-test
```

- Creates `YYYYMMDD_HHMMSS[_hangar-test]/` under `/home/serveradmin/captures` (override with `--output-root`).
- Records `video_highres.h264` plus `video_lores.h264` when the Picamera2 build supports a second encoder; otherwise it falls back automatically to a single high-res stream.
- Writes matching MSP snapshots to `telemetry.jsonl` and session metadata (camera configuration, handshake details) to `metadata.json`.
- Use `--tag` to label repeated runs and `--disable-lores` if you want to skip the low-res encoder entirely.
- Monitor `top` or `sudo vcgencmd pm` during runs to confirm the VideoCore hardware block handles the encode workload.

## Live Streaming Pipeline

The repository now exposes an explicit split between the **transmitter** (drone companion) and **receiver** (ground station) to keep the streaming path easy to navigate.

1. **Capture locally on the drone companion**
   ```bash
   scripts/run_transmitter.sh \
       --width 640 --height 480 --fps 30 \
       --encoding jpeg --jpeg-quality 95 \
       --msp-port /dev/serial0 --msp-baud 115200
   ```
   - Writes `video.mp4`, `telemetry.jsonl`, and `metadata.json` under `/home/serveradmin/captures/<timestamp>_<session>/`.
  - Streaming is enabled by default; update the destination with `--target-host/--target-port`, or add `--no-stream` to capture locally without an uplink.
  - The launcher bootstraps `.venv` with `uv venv` and installs `transmitter/requirements.txt` automatically before every run, making it safe to invoke from systemd.
  - Capture defaults to the `rpicam-vid | ffmpeg` pipeline (matches the working systemd service). Use `--camera auto` if you want OpenCV to probe libcamera/V4L2 devices instead.
  - Ensure `rpicam-vid` and `ffmpeg` are installed on the Pi; they power the default capture path.
  - UDP payloads are trimmed automatically: the transmitter drops JPEG quality (bounded by `--min-jpeg-quality`, default 40) and, if needed, downsizes the network stream to `--network-downscale-width` (default 640px) while keeping the local recording at full resolution.
  - Metadata includes the session id, resolution, frame rate, and local storage path so you can inspect or sync the dataset after a flight.

2. **(Optional) Stream live to the ground station**
   - Start the receiver on the ground (pick protocol to match the uplink):
     ```bash
     python receiver/receive.py --listen-host 0.0.0.0 --listen-port 8765 \
         --output-dir ground_runs --protocol udp
     ```
     - Creates a timestamped directory per connection with `metadata.json`, `telemetry.jsonl`, `video.mp4`, and matching frame assets.
     - Use `--max-sessions N` to stop automatically after serving `N` connections; `--video-codec` selects the muxer. Drop `--protocol udp` to remain on TCP.
  - Start streaming from the drone (UDP is the default protocol):
     ```bash
   scripts/run_transmitter.sh \
       --target-host <ground-ip> --target-port 8765 --protocol udp \
        --width 640 --height 480 --fps 30 \
        --encoding jpeg --jpeg-quality 85
   ```
   - UDP keeps latency low; large frames that exceed a single datagram are skipped (switch to TCP with `--protocol tcp` if you need lossless PNG uplink).
   - Local recording remains active even while streaming so you can retrieve the original dataset later.
   - Prefer H.264 on constrained links:
     ```bash
     scripts/run_transmitter.sh \
         --target-host 192.168.178.31 --target-port 8765 --protocol tcp \
         --video-port 5000 --encoding h264 --fps 30
     ```
     - Telemetry continues over TCP (JSON frames without embedded images).
     - The camera pipeline simultaneously multicasts H.264 over UDP (`udp://<ground-ip>:5000`). On the ground station, monitor or record with:
       ```bash
       ffplay -fflags nobuffer -flags low_delay "udp://0.0.0.0:5000?overrun_nonfatal=1&fifo_size=50000000"
       ```
       or
       ```bash
       ffmpeg -i "udp://0.0.0.0:5000?overrun_nonfatal=1&fifo_size=50000000" -c copy ground_runs/video-network.mp4
       ```
     - The transmitter still records the full-resolution run locally; only the network copy is recompressed.
     - Override the H.264 destination with `--video-host`/`--video-port` when the receiver listens elsewhere.

Both scripts rely only on Python's standard library plus `opencv-python`, which is already required for the existing mission-control tooling. The uplink path uses newline-delimited JSON; swapping in a different ground-station service or protocol is straightforward.

### Telemetry and Video Capture

- The transmitter now focuses solely on MSP collection and camera streaming. Specify the camera source with `--camera`, resolution via `--width/--height`, and frame rate with `--fps`.
- Local recordings land in `/home/serveradmin/captures/<session>` and include `video.mp4`, `telemetry.jsonl`, and `metadata.json`.
- Streaming stays compatible with `receiver/receive.py`; the JSON payloads (`hello` + `frame`) are unchanged.
- Use `--status-interval` (default 1 s) to keep an eye on live progress messages, and `--no-stream` when you want to capture locally without an uplink.
- Fine-tune bandwidth with `--jpeg-quality`, `--min-jpeg-quality`, and `--network-downscale-width` (set to 0 to disable resizing); these only affect the network copy, not the on-disk recording.
- Select `--encoding h264` when you want the network video as H.264: telemetry still arrives via JSON, while the camera pipeline delivers H.264 directly to `--video-host/--video-port`.
- Telemetry samples now include `height_over_ground_m`, populated from the MSP rangefinder when available (altitude fallback otherwise), so you can track AGL in logs and `telemetry.jsonl`.
- MSP telemetry is polled in a 100 Hz background thread and cached; each frame reuses the freshest sample and reports the age (`sample_age`) so you can see the sensor offset.
- JPEG remains the default uplink encoding; switch to `--encoding png` if you prefer lossless frames.

### COLMAP Reconstruction Helper

- Convert a captured session into a sparse 3D point cloud with:
  ```bash
  python tools/run_colmap_reconstruction.py captures/<session> \
      --fps 2 --max-frames 600 --single-camera
  ```
  This extracts frames with ffmpeg, runs COLMAP's feature extraction, sequential matching, and mapping stages, then exports `sparse_model.ply`.
- Supply camera intrinsics in `metadata.json` (`camera_matrix`) to keep COLMAP from re-estimating them; otherwise it falls back to automatic calibration.
- The script prefers the `pycolmap` Python bindings (`pip install pycolmap`); when they are unavailable it falls back to the `colmap` CLI (override with `--colmap-bin` if needed). Pass `--cpu` to force a CPU-only run. Tweak matching with `--matcher {sequential,exhaustive}` (default: exhaustive) and feature density with `--sift-max-features` / `--sift-peak-threshold` if the scene is texture-poor.
- Results live under `<session>/colmap_<timestamp>/` alongside the sparse model; extracted frames are deleted unless `--keep-frames` is set, and the COLMAP database is discarded automatically unless `--keep-db` is supplied.

### Deployment Notes

- Use `scripts/run_transmitter.sh` as the `ExecStart` target in your systemd unit (e.g. `/etc/systemd/system/onboard-cpu.service`). The helper script:
  1. Creates `.venv` with `uv venv` if missing.
  2. Runs `uv pip install --index-url https://www.piwheels.org/simple --only-binary=:all: -r transmitter/requirements.txt` so dependencies stay current while pulling pre-built wheels (avoids compiling on the Pi Zero 2).
  3. Launches `transmitter/transmit.py` with any CLI arguments you append to the unit.
- Ensure the host has the `uv` binary preinstalled (e.g. `pipx install uv`) since the launcher relies on it.
- The script also pre-creates `/home/serveradmin/captures` to keep datasets in a predictable location for retrieval.
- Ensure `rpicam-vid` (libcamera-apps) and `ffmpeg` are installed; they provide the default capture path on Raspberry Pi systems.
- When using a CSI camera, run `libcamera-hello --list-cameras` to verify detection; keep the default `--camera rpicam` unless you explicitly need a V4L2 device index.

## Docker Compose Orchestration

Use `docker-compose.yml` to spin up the full stack locally: storage (MinIO), the ground-station receiver, the GPU-backed detector stub, and the transmitter streamer. The stack is designed so you can swap in real camera hardware and detector models later without changing the topology.

**Services**

- `storage`: MinIO object storage with the console on port 9001. Buckets for captures, ground-station runs, and models are created automatically by `storage-init`.
- `receiver`: Listens for UDP frames/telemetry on port 8765 and writes them under `/data/ground_runs` (mounted as a named volume).
- `inference`: FastAPI server exposing the detector stub on port 8000. GPU scheduling flags are pre-configured for NVIDIA runtimes and the `/models` directory is mounted for future weights.
- `transmitter`: Streams frames to the receiver using UDP with a default 640x480 JPEG pipeline. A named volume holds `/home/serveradmin/captures`; uncomment the device mapping if you want to pass a host camera into the container.

**Quick start**

```bash
docker compose up --build
```

- Override `MINIO_ROOT_USER`/`MINIO_ROOT_PASSWORD` in a `.env` file if you want to change the storage credentials.
- View the MinIO console at http://localhost:9001 and the detector health endpoint at http://localhost:8000/healthz.
- To run the transmitter against a real camera, uncomment the `/dev/video0` device mapping in `docker-compose.yml` and adjust the transmitter CLI arguments as needed.

### Ansible Automation

- Use `ansible/deploy.yml` to provision the Pi, clone/update the repo, install `uv`, ensure the capture directory exists, and run the entrypoint script. Override variables as needed, for example:
  ```bash
  ansible-playbook ansible/deploy.yml \
      -e repo_path=/srv/onboard-cpu.git \
      -e work_tree=/opt/onboard-cpu \
      -e uv_version=0.9.5 \
      -e entrypoint_args_list="[\"--target-host\",\"192.168.178.188\",\"--protocol\",\"udp\"]"
  ```
- Change the runtime behaviour by editing `scripts/entrypoint.sh` (default: launches `scripts/run_transmitter.sh`) or by passing arguments via `entrypoint_args_list`.
- The playbook marks both scripts executable and relies on PiWheels with `uv pip install --index-url https://www.piwheels.org/simple`, so no native compilation happens on the Pi Zero 2.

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
