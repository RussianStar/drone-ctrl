#hi
#!/usr/bin/env python3
"""Automated takeoff→hover→landing test with telemetry/video capture."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from dataclasses import asdict
from enum import Enum, auto
from pathlib import Path
from queue import Empty
from threading import Event, Thread
from typing import Iterable, Optional

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[0]
    sys.modules.pop("hover_test", None)
    sys.path.insert(0, str(project_root.parent))
    from hover_test.config import HoverTestConfig, load_config  # type: ignore
    from hover_test.controllers import PIController, RateLimiter, clamp  # type: ignore
    from hover_test.flow_providers import FLOW_PRESETS, build_parameters  # type: ignore
    from hover_test.msp_iface import MspInterface  # type: ignore
    from hover_test.profiles import RampProfile  # type: ignore
    from hover_test.recorders import EventLogger, TelemetryRecorder, VideoFrameRecorder  # type: ignore
    from hover_test.sensors import FlowProcessor, RangefinderFilter  # type: ignore
    from hover_test.session import create_session  # type: ignore
else:
    from .config import HoverTestConfig, load_config
    from .controllers import PIController, RateLimiter, clamp
    from .flow_providers import FLOW_PRESETS, build_parameters
    from .msp_iface import MspInterface
    from .profiles import RampProfile
    from .recorders import EventLogger, TelemetryRecorder, VideoFrameRecorder
    from .sensors import FlowProcessor, RangefinderFilter
    from .session import create_session


class HoverState(Enum):
    IDLE = auto()
    ARMING = auto()
    TAKEOFF_RAMP = auto()
    CLIMB = auto()
    HOVER = auto()
    DESCENT = auto()
    LANDING = auto()
    COMPLETE = auto()
    ABORT = auto()


def build_parser() -> argparse.ArgumentParser:
    providers_hint = ", ".join(sorted(FLOW_PRESETS))
    parser = argparse.ArgumentParser(description="Execute hover test sequence and capture telemetry.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"), help="Configuration file.")
    parser.add_argument("--session-root", type=Path, default=None, help="Override root directory for session logs.")
    parser.add_argument("--tag", type=str, default=None, help="Optional run tag appended to session directory.")
    parser.add_argument(
        "--flow-provider",
        type=str,
        default=None,
        help=f"Override optical flow provider preset (options: {providers_hint}).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run without sending MSP control frames.")
    parser.add_argument("--no-video", action="store_true", help="Disable video frame capture.")
    parser.add_argument("--no-telemetry", action="store_true", help="Skip telemetry database logging (events still recorded).")
    parser.add_argument("--max-duration", type=float, default=None, help="Failsafe timeout in seconds.")
    return parser


def _create_camera_stream(config: HoverTestConfig) -> "CameraStream":
    from drone.mission_control.drivers.camera import CameraConfig as DriverCameraConfig
    from drone.mission_control.drivers.camera import CameraStream

    cam_cfg = DriverCameraConfig(
        source=config.camera.source,
        resolution=config.camera.resolution,
        backend=config.camera.backend,
        fov_deg=160.0,
        mount_tilt_deg=45.0,
        gstreamer_pipeline=config.camera.gstreamer_pipeline,
    )
    stream = CameraStream(cam_cfg)
    stream.start()
    return stream


def _spin_telemetry_worker(
    *,
    recorder: Optional[TelemetryRecorder],
    queue,
    stop_event: Event,
) -> Thread:
    def worker() -> None:
        last_flush = time.monotonic()
        while not stop_event.is_set() or (queue and not queue.empty()):
            try:
                sample = queue.get(timeout=0.2)
            except Empty:
                continue
            if recorder:
                recorder.record_sample(sample, wall_time=time.time())
            if recorder and (time.monotonic() - last_flush) > 1.0:
                recorder.flush()
                last_flush = time.monotonic()
    thread = Thread(target=worker, name="telemetry-recorder", daemon=True)
    thread.start()
    return thread


def _state_change(logger: EventLogger, state: HoverState, **fields) -> None:
    logger.info("state_change", state=state.name, **fields)
    extra = ", ".join(f"{key}={value}" for key, value in fields.items())
    message = f"[state] {state.name}"
    if extra:
        message += f" ({extra})"
    print(message, flush=True)


def _serialize_config(config: HoverTestConfig, destination: Path) -> None:
    payload = {
        "hover": asdict(config.hover),
        "rc": asdict(config.rc),
        "camera": {
            "source": config.camera.source,
            "resolution": list(config.camera.resolution),
            "fps": config.camera.fps,
            "backend": config.camera.backend,
            "gstreamer_pipeline": config.camera.gstreamer_pipeline,
        },
        "flow": {"provider": config.flow.provider, "overrides": config.flow.overrides},
        "logging": {
            "root": str(config.logging.root),
            "telemetry_db": config.logging.telemetry_db,
            "events_file": config.logging.events_file,
            "frames_dir": config.logging.frames_dir,
            "copy_config": config.logging.copy_config,
            "flush_every": config.logging.flush_every,
            "video_quality": config.logging.video_quality,
        },
        "msp": {
            "port": config.msp.port,
            "baud": config.msp.baud,
            "control_channels": config.msp.control_channels,
            "control_rate_hz": config.msp.control_rate_hz,
            "poll_rates": config.msp.poll_rates,
        },
        "fail_safe": asdict(config.fail_safe),
    }
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def clamp_angle(value_deg: float, limit_deg: float) -> float:
    return clamp(value_deg, -limit_deg, limit_deg)


def norm_from_angle(angle_deg: float, limit_deg: float) -> float:
    if limit_deg <= 0:
        return 0.0
    return clamp(angle_deg / limit_deg, -1.0, 1.0)


def run(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    config = load_config(args.config)
    if args.flow_provider:
        config.flow.provider = args.flow_provider

    is_dry_run = bool(args.dry_run)

    session_root = args.session_root or config.logging.root
    session = create_session(
        session_root,
        telemetry_name=config.logging.telemetry_db,
        events_name=config.logging.events_file,
        frames_dir=config.logging.frames_dir,
        tag=args.tag,
    )

    print(f"[hover-test] Session directory: {session.base_dir}")
    if is_dry_run:
        print("[hover-test] Dry-run mode active: MSP frames are not transmitted.")

    if config.logging.copy_config:
        try:
            _serialize_config(config, session.base_dir / "config_used.json")
        except Exception:
            pass

    telemetry_recorder = None if args.no_telemetry else TelemetryRecorder(
        session.telemetry_db,
        commit_interval=config.logging.flush_every,
    )
    event_logger = EventLogger(session.events_file)
    video_recorder: Optional[VideoFrameRecorder] = None
    if not args.no_video and not is_dry_run:
        try:
            video_recorder = VideoFrameRecorder(session.frames_dir, quality=config.logging.video_quality)
        except Exception as exc:
            event_logger.info("video_init_failed", error=str(exc))
            video_recorder = None

    stop_event = Event()
    msp: Optional[MspInterface] = None
    telemetry_queue = None
    telemetry_thread: Optional[Thread] = None

    def _handle_signal(signum, frame):  # type: ignore[unused-argument]
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    flow_processor: Optional[FlowProcessor]
    if is_dry_run:
        flow_processor = None
    else:
        try:
            flow_params = build_parameters(config.flow.provider, config.flow.overrides)
            flow_processor = FlowProcessor(flow_params)
        except Exception as exc:
            message = (
                "Failed to initialise optical flow (did you fix drone/mission_control/perception/optical_flow.py?)."
            )
            event_logger.info("flow_init_failed", error=str(exc))
            print(message, file=sys.stderr)
            print(f"Underlying error: {exc}", file=sys.stderr)
            if telemetry_recorder:
                telemetry_recorder.close()
            if video_recorder:
                video_recorder.close()
            event_logger.close()
            return 1
    range_filter = RangefinderFilter(window=5)

    msp = MspInterface(msp_config=config.msp, rc_config=config.rc, loop_hz=config.hover.loop_hz, dry_run=args.dry_run)
    msp.start()
    telemetry_queue = msp.telemetry_queue()
    telemetry_thread = _spin_telemetry_worker(recorder=telemetry_recorder, queue=telemetry_queue, stop_event=stop_event)

    camera_stream = None
    if not is_dry_run:
        try:
            camera_stream = _create_camera_stream(config)
        except Exception as exc:
            event_logger.info("camera_init_failed", error=str(exc))
            if msp is not None:
                msp.close()
            if telemetry_recorder:
                telemetry_recorder.close()
            event_logger.close()
            if video_recorder:
                video_recorder.close()
            return 1

    altitude_controller = PIController(
        kp=config.hover.kp_z,
        ki=config.hover.ki_z,
        integral_limit=config.hover.altitude_integral_limit,
    )
    vx_controller = PIController(
        kp=config.hover.kp_v,
        ki=config.hover.ki_v,
        integral_limit=config.hover.velocity_integral_limit,
    )
    vy_controller = PIController(
        kp=config.hover.kp_v,
        ki=config.hover.ki_v,
        integral_limit=config.hover.velocity_integral_limit,
    )
    throttle_limiter = RateLimiter(config.hover.throttle_rate_limit)
    roll_limiter = RateLimiter(config.hover.attitude_rate_limit)
    pitch_limiter = RateLimiter(config.hover.attitude_rate_limit)

    climb_profile = RampProfile(rate=config.hover.climb_rate_mps)
    descent_profile = RampProfile(rate=config.hover.descent_rate_mps)

    state = HoverState.IDLE
    _state_change(event_logger, state)

    loop_hz = config.hover.loop_hz
    loop_dt = 1.0 / loop_hz
    next_tick = time.monotonic()
    hover_timer_start: Optional[float] = None
    target_altitude = config.hover.target_height_m
    altitude_setpoint = 0.0
    throttle_cmd = clamp(config.hover.hover_throttle_guess + 0.05, 0.0, 1.0)
    roll_cmd_deg = 0.0
    pitch_cmd_deg = 0.0
    last_flow_time = time.monotonic()
    last_range_time = time.monotonic()
    landing_start: Optional[float] = None

    start_time = time.monotonic()
    sim_altitude = 0.0
    mission_error: Optional[str] = None
    exit_code = 1
    status_interval = 1.0
    next_status_time = time.monotonic() + status_interval

    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if args.max_duration and (now - start_time) > args.max_duration:
                _state_change(event_logger, HoverState.ABORT, reason="max_duration_exceeded")
                state = HoverState.ABORT
                break

            if camera_stream is not None:
                frame = camera_stream.read()
                frame_image = frame.image if frame else None
                frame_ts = frame.timestamp if frame else now
            else:
                frame_image = None
                frame_ts = now

            if is_dry_run:
                altitude_m = sim_altitude
                last_range_time = now
            else:
                sample = msp.latest("rangefinder")
                range_m = None
                if sample and sample.data is not None:
                    range_m = float(sample.data)
                    range_filter.window = 5
                    last_range_time = now
                altitude_m = range_filter.update(range_m)

                if altitude_m is None and (now - last_range_time) > config.fail_safe.rangefinder_timeout_s:
                    _state_change(event_logger, HoverState.ABORT, reason="rangefinder_timeout")
                    state = HoverState.ABORT
                    break

            min_flow_height = config.hover.min_valid_height_m
            if state in (HoverState.TAKEOFF_RAMP, HoverState.CLIMB):
                liftoff_floor = max(0.0, config.hover.liftoff_altitude_m * 0.5)
                min_flow_height = min(min_flow_height, liftoff_floor)

            flow_valid = False
            vx_body = 0.0
            vy_body = 0.0
            flow_quality = 0.0
            if (
                not is_dry_run
                and flow_processor is not None
                and frame_image is not None
                and altitude_m is not None
            ):
                measurement = flow_processor.step(frame_image, altitude_m, frame_ts)
                vx_body = measurement.vx_body
                vy_body = measurement.vy_body
                flow_quality = measurement.quality
                quality_ok = measurement.valid and flow_quality >= config.hover.flow_quality_min
                altitude_ok = altitude_m >= min_flow_height
                if quality_ok and not altitude_ok and state == HoverState.TAKEOFF_RAMP:
                    scale = clamp(altitude_m / max(min_flow_height, 1e-3), 0.0, 1.0)
                    vx_body *= scale
                    vy_body *= scale
                if quality_ok:
                    last_flow_time = now
                flow_valid = quality_ok and (altitude_ok or state in (HoverState.TAKEOFF_RAMP, HoverState.CLIMB))

            if is_dry_run:
                vx_controller.freeze(True)
                vy_controller.freeze(True)
            else:
                if not flow_valid and (now - last_flow_time) > config.fail_safe.flow_timeout_s:
                    vx_controller.freeze(True)
                    vy_controller.freeze(True)
                else:
                    vx_controller.freeze(False)
                    vy_controller.freeze(False)

            if altitude_m is None:
                altitude_controller.freeze(True)
            else:
                altitude_controller.freeze(False)

            # State machine transitions
            if state == HoverState.IDLE:
                msp.neutralise()
                msp.set_angle_mode(True)
                msp.send(force=True)
                state = HoverState.ARMING
                _state_change(event_logger, state)
                arm_start = now
                next_tick = time.monotonic() + loop_dt
                continue

            if state == HoverState.ARMING:
                msp.arm()
                msp.apply_throttle(0.0)
                msp.apply_roll(0.0)
                msp.apply_pitch(0.0)
                msp.apply_yaw(config.hover.yaw_norm)
                msp.send(force=True)
                if now - arm_start > 1.0:
                    state = HoverState.TAKEOFF_RAMP
                    _state_change(event_logger, state)
                time.sleep(loop_dt)
                next_tick = time.monotonic() + loop_dt
                continue

            if state == HoverState.TAKEOFF_RAMP:
                throttle_cmd = clamp(throttle_cmd + 0.004, 0.0, 0.95)
                if altitude_m is not None and altitude_m > config.hover.liftoff_altitude_m:
                    altitude_controller.reset()
                    climb_profile.reset(altitude_m)
                    state = HoverState.CLIMB
                    _state_change(event_logger, state)
                elif now - start_time > config.hover.hover_time_s * 2:
                    state = HoverState.ABORT
                    _state_change(event_logger, state, reason="liftoff_timeout")
            elif state == HoverState.CLIMB:
                if altitude_m is not None:
                    altitude_setpoint = climb_profile.step_up_to(target_altitude, loop_dt)
                    z_error = altitude_setpoint - altitude_m
                    throttle_cmd = config.hover.hover_throttle_guess + altitude_controller.step(z_error, loop_dt)
                    if abs(altitude_setpoint - target_altitude) < 1e-3 and abs(z_error) < 0.05:
                        hover_timer_start = now
                        state = HoverState.HOVER
                        _state_change(event_logger, state)
                else:
                    throttle_cmd = clamp(throttle_cmd, 0.0, 1.0)
            elif state == HoverState.HOVER:
                if altitude_m is not None:
                    altitude_setpoint = target_altitude
                    z_error = altitude_setpoint - altitude_m
                    throttle_cmd = config.hover.hover_throttle_guess + altitude_controller.step(z_error, loop_dt)
                if hover_timer_start is not None and (now - hover_timer_start) >= config.hover.hover_time_s:
                    descent_profile.reset(altitude_setpoint)
                    state = HoverState.DESCENT
                    _state_change(event_logger, state)
            elif state == HoverState.DESCENT:
                if altitude_m is not None:
                    altitude_setpoint = descent_profile.step_down_to(config.hover.landing_altitude_m, loop_dt)
                    z_error = altitude_setpoint - altitude_m
                    throttle_cmd = config.hover.hover_throttle_guess + altitude_controller.step(z_error, loop_dt)
                    if altitude_m <= config.hover.landing_altitude_m:
                        landing_start = now
                        state = HoverState.LANDING
                        _state_change(event_logger, state)
            elif state == HoverState.LANDING:
                throttle_cmd = clamp(throttle_cmd - 0.01, 0.0, 1.0)
                if altitude_m is not None and altitude_m <= config.hover.touchdown_altitude_m:
                    state = HoverState.COMPLETE
                    _state_change(event_logger, state)
                elif landing_start and (now - landing_start) > 5.0:
                    state = HoverState.COMPLETE
                    _state_change(event_logger, state, reason="landing_timeout")

            if state in {HoverState.COMPLETE, HoverState.ABORT}:
                break

            # XY control only if flow valid
            roll_cmd_deg = 0.0
            pitch_cmd_deg = 0.0
            if flow_valid:
                pitch_cmd_deg = clamp_angle(vx_controller.step(-vx_body, loop_dt), config.hover.pitch_max_deg)
                roll_cmd_deg = clamp_angle(vy_controller.step(-vy_body, loop_dt), config.hover.roll_max_deg)
            else:
                vx_controller.reset()
                vy_controller.reset()

            roll_norm = norm_from_angle(roll_limiter.step(roll_cmd_deg, loop_dt), config.hover.angle_limit_deg)
            pitch_norm = norm_from_angle(pitch_limiter.step(pitch_cmd_deg, loop_dt), config.hover.angle_limit_deg)
            throttle_norm = clamp(throttle_limiter.step(throttle_cmd, loop_dt), 0.0, 1.0)

            msp.apply_roll(roll_norm)
            msp.apply_pitch(pitch_norm)
            msp.apply_yaw(config.hover.yaw_norm)
            msp.apply_throttle(throttle_norm)
            msp.send()

            status_now = time.monotonic()
            if status_now >= next_status_time:
                alt_text = f"{altitude_m:.2f}m" if altitude_m is not None else "--"
                vx_text = f"{vx_body:.2f}" if flow_valid else "--"
                vy_text = f"{vy_body:.2f}" if flow_valid else "--"
                print(
                    f"[hover-test] ctrl throttle={throttle_norm:.2f} vx={vx_text} m/s vy={vy_text} m/s alt={alt_text}",
                    flush=True,
                )
                next_status_time = status_now + status_interval

            if telemetry_recorder:
                telemetry_recorder.record_control(
                    timestamp=time.time(),
                    monotonic_ts=now,
                    state=state.name,
                    altitude_m=altitude_m,
                    altitude_sp_m=altitude_setpoint,
                    vx_mps=vx_body if flow_valid else None,
                    vy_mps=vy_body if flow_valid else None,
                    flow_quality=flow_quality if flow_valid else None,
                    roll_deg=roll_cmd_deg,
                    pitch_deg=pitch_cmd_deg,
                    throttle_norm=throttle_norm,
                    rc_values=msp.rc_snapshot(),
                    flags=["flow_valid"] if flow_valid else [],
                )

            if frame_image is not None and video_recorder:
                try:
                    video_recorder.write(frame_image, frame_ts)
                except Exception as exc:
                    event_logger.info("video_write_failed", error=str(exc))
                    video_recorder = None

            if is_dry_run:
                if state == HoverState.TAKEOFF_RAMP:
                    target_sim_alt = max(config.hover.liftoff_altitude_m * 1.5, min(target_altitude, config.hover.target_height_m))
                elif state in (HoverState.CLIMB, HoverState.HOVER, HoverState.DESCENT):
                    target_sim_alt = max(0.0, altitude_setpoint)
                elif state == HoverState.LANDING:
                    target_sim_alt = 0.0
                elif state == HoverState.COMPLETE:
                    target_sim_alt = 0.0
                else:
                    target_sim_alt = sim_altitude
                sim_altitude += (target_sim_alt - sim_altitude) * 0.2
                if sim_altitude < 0.0:
                    sim_altitude = 0.0

            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            next_tick += loop_dt
    except Exception as exc:
        mission_error = str(exc)
        event_logger.info("mission_exception", error=mission_error)
        state = HoverState.ABORT
    finally:
        stop_event.set()
        duration = time.monotonic() - start_time
        if state == HoverState.COMPLETE and mission_error is None:
            event_logger.info("mission_complete", duration=duration)
            exit_code = 0
        else:
            event_logger.info("mission_ended", state=state.name, duration=duration, error=mission_error)
        if msp is not None:
            try:
                msp.disarm()
                msp.neutralise()
                msp.send(force=True)
            except Exception:
                pass
            msp.close()

        if camera_stream is not None:
            try:
                camera_stream.stop()
            except Exception:
                pass

        if telemetry_thread is not None:
            telemetry_thread.join(timeout=2.0)

        if telemetry_recorder:
            telemetry_recorder.close()
        if video_recorder:
            video_recorder.close()
        event_logger.close()

        print(
            "[hover-test] Mission finished with state {state} (duration {duration:.2f}s).".format(
                state=state.name,
                duration=duration,
            ),
            flush=True,
        )
        if mission_error:
            print(f"[hover-test] Error detail: {mission_error}", flush=True)

    return exit_code


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
