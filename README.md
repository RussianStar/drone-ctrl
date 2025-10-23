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

1. **Start the ground-station receiver**
   ```bash
   python receiver/receive.py --listen-host 0.0.0.0 --listen-port 8765 --output-dir ground_runs
   ```
   - Creates a timestamped session directory per connection with `metadata.json`, `telemetry.jsonl`, and `frames/*.jpg`.
   - Use `--max-sessions N` to stop automatically after serving `N` connections.

2. **Launch the drone-side transmitter**
   ```bash
   python transmitter/transmit.py --target-host <ground-ip> --target-port 8765 \
       --camera 0 --resolution 640x480 --hz 30 \
       --msp-port /dev/serial0 --baud 115200
   ```
   - Streams JPEG frames and MSP-derived telemetry as newline-delimited JSON messages.
   - Sends an initial `hello` banner followed by `frame` messages containing telemetry, timestamps, and the base64-encoded image payload.

Both scripts rely only on Python's standard library plus `opencv-python`, which is already required for the existing mission-control tooling. The TCP protocol is intentionally lightweight (JSON lines) so the ground service can be replaced or extended easily.
