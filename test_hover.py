#!/usr/bin/env python3
"""
Automated hover test using Betaflight MSP control with rangefinder telemetry streamed over MSP.

Sequence:
 1. Pre-flight checks for flight controller readiness and MSP-provided rangefinder availability.
 2. Stick-arm using RC channel commands streamed over MSP_SET_RAW_RC.
 3. Gentle throttle ramp until liftoff detected from MSP rangefinder data.
 4. Altitude hold around 1000 mm using a simple PI controller for 30 seconds.
 5. Controlled landing with throttle ramp-down and disarm gesture.

All MSP telemetry responses and controller state samples are persisted as JSON lines
in a timestamped log file under ./logs for post-flight analysis.
"""

import json
import logging
import os
import struct
import threading
import time
from datetime import datetime
from pathlib import Path

import serial


PORT = "/dev/serial0"
BAUD = 115200
SEND_HZ = 100

MSP_STATUS_EX = 150
MSP_SET_RAW_RC = 200
MSP_ATTITUDE = 108
MSP_ALTITUDE = 109
MSP_ANALOG = 110
MSP_RANGEFINDER = 58


FLAG_NAMES = [
    "ARM_SWITCH",
    "FAILSAFE",
    "RXLOSS",
    "BADRX",
    "BOXFAILSAFE",
    "RUNAWAY_TAKEOFF",
    "THROTTLE",
    "ANGLE",
    "BOOTGRACE",
    "NOPREARM",
    "LOAD",
    "CALIB",
    "CLI",
    "CMS_MENU",
    "OSD_MENU",
    "BST",
    "MSP",
    "PARALYZE",
    "GPS",
    "RESCUE_SW",
    "RESCUE_THROTTLE",
    "RPMFILTER",
    "MOTOR_PROTOCOL",
    "DSHOT_BITBANG",
    "ESC_SENSOR",
    "HARDWARE_FAILURE",
    "ANTIGRAVITY",
    "ACRO_TRAINER",
    "ARMING_DISABLED",
    "COMPASS_CAL",
    "ACC_CAL",
    "GYRO",
    "BAT",
]


def load_hover_settings(settings_path=None, logger=None):
    """Load hover configuration from JSON with safe fallbacks."""
    defaults = {
        "height_cm": 100.0,
        "hold_seconds": 30.0,
        "spool_ramp_seconds": 2.5,
        "landing_ramp_seconds": 4.0,
        "liftoff_timeout_seconds": 12.0,
        "max_hover_seconds": 60.0,
        "ground_proximity_max_cm": 40.0,
        "max_valid_distance_mm": 4000.0,
        "min_valid_distance_mm": 30.0,
        "ground_baseline_margin_cm": 1.5,
    }

    env_path = os.getenv("HOVER_SETTINGS_PATH")
    path = Path(settings_path or env_path or (Path(__file__).with_name("hover_settings.json")))
    log = logger or logging.getLogger("test_hover")

    if not path.exists():
        log.info("Hover settings file %s not found; using defaults", path)
        return defaults.copy()

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("Unable to parse hover settings %s (%s); using defaults", path, exc)
        return defaults.copy()

    if not isinstance(data, dict):
        log.warning("Hover settings %s must be a JSON object; using defaults", path)
        return defaults.copy()

    settings = defaults.copy()

    def _coerce(name, cast=float, minimum=None):
        if name not in data:
            return
        value = data[name]
        try:
            coerced = cast(value)
        except (TypeError, ValueError):
            log.warning("Invalid type for %s in %s (%r); reverting to default", name, path, value)
            return
        if minimum is not None and coerced < minimum:
            log.warning("%s in %s below minimum %.2f; reverting to default", name, path, minimum)
            return
        settings[name] = coerced

    _coerce("height_cm", cast=float, minimum=30.0)
    _coerce("hold_seconds", cast=float, minimum=5.0)
    _coerce("spool_ramp_seconds", cast=float, minimum=0.1)
    _coerce("landing_ramp_seconds", cast=float, minimum=0.1)
    _coerce("liftoff_timeout_seconds", cast=float, minimum=5.0)
    _coerce("max_hover_seconds", cast=float, minimum=20.0)
    _coerce("ground_proximity_max_cm", cast=float, minimum=5.0)
    _coerce("max_valid_distance_mm", cast=float, minimum=500.0)
    _coerce("min_valid_distance_mm", cast=float, minimum=5.0)
    _coerce("ground_baseline_margin_cm", cast=float, minimum=0.0)

    target_mm = settings["height_cm"] * 10.0
    if settings["max_hover_seconds"] <= settings["hold_seconds"]:
        settings["max_hover_seconds"] = max(settings["hold_seconds"] + 5.0, defaults["max_hover_seconds"])
        log.info(
            "Adjusted max_hover_seconds to %.1f to exceed hold duration (%.1f)",
            settings["max_hover_seconds"],
            settings["hold_seconds"],
        )
    if settings["max_valid_distance_mm"] <= target_mm:
        settings["max_valid_distance_mm"] = max(target_mm + 200.0, defaults["max_valid_distance_mm"])
        log.info(
            "Adjusted max_valid_distance_mm to %.1f for target height %.1f",
            settings["max_valid_distance_mm"],
            target_mm,
        )

    if settings["min_valid_distance_mm"] >= settings["max_valid_distance_mm"]:
        settings["min_valid_distance_mm"] = max(10.0, min(target_mm * 0.25, settings["max_valid_distance_mm"] * 0.25))
        log.info(
            "Adjusted min_valid_distance_mm to %.1f to maintain ordering with max_valid_distance_mm %.1f",
            settings["min_valid_distance_mm"],
            settings["max_valid_distance_mm"],
        )

    return settings


def frame_for(ch8):
    payload = struct.pack("<8H", *ch8)
    size = len(payload)
    chk = size ^ MSP_SET_RAW_RC
    for b in payload:
        chk ^= b
    return b"$M<" + bytes([size, MSP_SET_RAW_RC]) + payload + bytes([chk])


def build_msp_v1_frame(cmd, payload=b""):
    size = len(payload)
    chk = size ^ cmd
    for b in payload:
        chk ^= b
    return b"$M<" + bytes([size, cmd]) + payload + bytes([chk])


def _crc8_dvb_s2(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0xD5) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def build_msp_v2_frame(cmd, payload=b"", flags=0):
    size = len(payload)
    header = bytearray(b"$X<")
    header.append(flags & 0xFF)
    header.extend(struct.pack("<H", cmd & 0xFFFF))
    header.extend(struct.pack("<H", size & 0xFFFF))
    body = bytes(payload)
    checksum = _crc8_dvb_s2(bytes(header[3:]) + body)
    return bytes(header) + body + bytes([checksum])


def decode_flags(bits):
    return [name for i, name in enumerate(FLAG_NAMES) if bits is not None and (bits >> i) & 1 and i < len(FLAG_NAMES)]


class RcStreamer:
    def __init__(self, ser, hz=SEND_HZ, write_lock=None):
        self.ser = ser
        self.period = 1.0 / hz
        self._lock = threading.Lock()
        self._frame = frame_for([1500, 1500, 900, 1500, 1500, 1500, 1500, 1500])
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._write_lock = write_lock

    def start(self):
        self._th.start()

    def stop(self):
        self._stop.set()
        self._th.join(timeout=1.0)

    def set(self, ch8):
        with self._lock:
            self._frame = frame_for(ch8)

    def _run(self):
        next_t = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                frame = self._frame
            try:
                if self._write_lock:
                    with self._write_lock:
                        self.ser.write(frame)
                else:
                    self.ser.write(frame)
            except Exception:
                pass
            next_t += self.period
            sleep = next_t - time.monotonic()
            time.sleep(sleep if sleep > 0 else 0)


class MSPClient:
    def __init__(self, ser, write_lock=None):
        self.ser = ser
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._write_lock = write_lock

    def request(self, cmd, payload=b"", timeout=0.25, version=1, flags=0, allow_v1_fallback=True):
        attempts = [version]
        if version == 2 and allow_v1_fallback and version != 1:
            attempts.append(1)

        for ver in attempts:
            with self._lock:
                if ver == 2:
                    frame = build_msp_v2_frame(cmd, payload, flags=flags)
                else:
                    frame = build_msp_v1_frame(cmd & 0xFF, payload)
                self._write_frame(frame)
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                chunk = self.ser.read(200)
                if chunk:
                    self._buf.extend(chunk)
                    parsed = self._maybe_extract(cmd)
                    if parsed is not None:
                        return parsed
                else:
                    time.sleep(0.002)
        return None

    def _write_frame(self, frame_bytes):
        if self._write_lock:
            with self._write_lock:
                self.ser.write(frame_bytes)
        else:
            self.ser.write(frame_bytes)

    def _maybe_extract(self, desired_cmd):
        while True:
            start = self._buf.find(b"$")
            if start < 0:
                if len(self._buf) > 512:
                    del self._buf[:-4]
                return None
            if start > 0:
                del self._buf[:start]
            if len(self._buf) < 6:
                return None

            marker = self._buf[1:3]
            if marker == b"M>":
                if len(self._buf) < 6:
                    return None
                size = self._buf[3]
                total_len = 6 + size
                if len(self._buf) < total_len:
                    return None
                cmd = self._buf[4]
                payload = bytes(self._buf[5 : 5 + size])
                checksum = self._buf[5 + size]
                chk = size ^ cmd
                for b in payload:
                    chk ^= b
                del self._buf[:total_len]
                if chk != checksum:
                    continue
                if cmd == (desired_cmd & 0xFF):
                    return payload
                continue

            if marker == b"X>":
                if len(self._buf) < 9:
                    return None
                flags = self._buf[3]
                cmd = self._buf[4] | (self._buf[5] << 8)
                size = self._buf[6] | (self._buf[7] << 8)
                total_len = 9 + size
                if len(self._buf) < total_len:
                    return None
                payload = bytes(self._buf[8 : 8 + size])
                checksum = self._buf[8 + size]
                calculated = _crc8_dvb_s2(bytes(self._buf[3 : 8 + size]))
                del self._buf[:total_len]
                if checksum != calculated:
                    continue
                if cmd == desired_cmd:
                    return payload
                continue

            # Unknown marker, discard leading byte and retry
            del self._buf[0]
            if len(self._buf) == 0:
                return None


class TelemetrySampler:
    CMDS = [MSP_STATUS_EX, MSP_ATTITUDE, MSP_ALTITUDE, MSP_ANALOG, MSP_RANGEFINDER]

    def __init__(self, client):
        self.client = client
        self.last = {}
        self._idx = 0
        self._last_range_mm = None
        self._last_range_time = 0.0
        self._last_altitude_mm = None
        self._last_altitude_time = 0.0

    def poll(self):
        cmd = self.CMDS[self._idx]
        if cmd == MSP_RANGEFINDER:
            payload = self.client.request(cmd, version=2)
        else:
            payload = self.client.request(cmd)
        if payload is not None:
            now = time.time()
            if cmd == MSP_STATUS_EX:
                self.last["status_ex"] = self._parse_status(payload)
            elif cmd == MSP_ATTITUDE:
                self.last["attitude"] = self._parse_attitude(payload)
            elif cmd == MSP_ALTITUDE:
                parsed = self._parse_altitude(payload)
                self.last["altitude"] = parsed
                altitude_raw = parsed.get("altitude_raw")
                if altitude_raw is not None:
                    self._last_altitude_mm = int(altitude_raw)
                    self._last_altitude_time = now
            elif cmd == MSP_ANALOG:
                self.last["analog"] = self._parse_analog(payload)
            elif cmd == MSP_RANGEFINDER:
                parsed = self._parse_rangefinder(payload)
                self.last["rangefinder"] = parsed
                distance_mm = parsed.get("distance_mm")
                if distance_mm is not None:
                    self._last_range_mm = distance_mm
                    self._last_range_time = now
        self._idx = (self._idx + 1) % len(self.CMDS)
        return self.last.copy()

    def get_rangefinder_mm(self, max_age=0.4):
        if self._last_range_mm is None:
            return None
        if max_age is not None and (time.time() - self._last_range_time) > max_age:
            return None
        return int(self._last_range_mm)

    def get_altitude_mm(self, max_age=0.5):
        if self._last_altitude_mm is None:
            return None
        if max_age is not None and (time.time() - self._last_altitude_time) > max_age:
            return None
        return int(self._last_altitude_mm)

    @staticmethod
    def _parse_status(payload):
        data = {
            "raw": payload.hex(),
            "timestamp": time.time(),
        }
        if len(payload) >= 22:
            cycle_time, i2c_errors, sensors, flight_modes, config_profile, pid_profile, system_load, gyro_cycle_time, arming_flags = struct.unpack(
                "<HHIIBBII", payload[:22]
            )
            data.update(
                {
                    "cycle_time": cycle_time,
                    "i2c_errors": i2c_errors,
                    "sensors_mask": sensors,
                    "flight_modes": flight_modes,
                    "config_profile": config_profile,
                    "pid_profile": pid_profile,
                    "system_load": system_load,
                    "gyro_cycle_time": gyro_cycle_time,
                    "arming_flags": arming_flags,
                    "arming_flag_names": decode_flags(arming_flags),
                }
            )
        return data

    @staticmethod
    def _parse_attitude(payload):
        data = {
            "raw": payload.hex(),
            "timestamp": time.time(),
        }
        if len(payload) >= 6:
            roll, pitch, yaw = struct.unpack("<hhh", payload[:6])
            data.update(
                {
                    "roll_deg": roll / 10.0,
                    "pitch_deg": pitch / 10.0,
                    "yaw_deg": yaw / 10.0,
                }
            )
        return data

    @staticmethod
    def _parse_altitude(payload):
        data = {
            "raw": payload.hex(),
            "timestamp": time.time(),
        }
        if len(payload) >= 6:
            altitude_raw, vario = struct.unpack("<ih", payload[:6])
            data.update(
                {
                    "altitude_raw": altitude_raw,
                    "vario_raw": vario,
                }
            )
        return data

    @staticmethod
    def _parse_analog(payload):
        return {
            "raw": payload.hex(),
            "timestamp": time.time(),
        }

    @staticmethod
    def _parse_rangefinder(payload):
        data = {
            "raw": payload.hex(),
            "timestamp": time.time(),
        }
        distance_cm = None
        status = None
        if len(payload) >= 3:
            distance_cm, status = struct.unpack_from("<hB", payload, 0)
        elif len(payload) >= 2:
            (distance_cm,) = struct.unpack_from("<h", payload, 0)
            status = 0
        if status is not None:
            data["status"] = status
        if distance_cm is not None:
            if distance_cm <= 0 or (status is not None and status not in (0, 1)):
                data["distance_mm"] = None
            else:
                data["distance_mm"] = int(distance_cm * 10)
        return data


class HoverController:
    TARGET_MM = 1000
    HOLD_SECONDS = 30.0
    LOOP_HZ = 40
    IDLE_THROTTLE = 900
    SPOOL_THROTTLE = 1100
    MAX_ASCENT_THROTTLE = 1600
    MAX_HOVER_THROTTLE = 1700
    MIN_VALID_MM = 50
    LIFTOFF_DETECT_MM = 150
    TOLERANCE_MM = 80
    MAX_SENSOR_GAP = 0.5
    LIFTOFF_TIMEOUT = 12.0

    def __init__(self, port=PORT, baud=BAUD, settings_path=None):
        self.port = port
        self.baud = baud
        self.logger = logging.getLogger("test_hover")
        self.serial = None
        self.rc = None
        self.msp = None
        self.telemetry = None
        self.log_file = None
        self._setup_logging()
        self._aux_default = [1500, 1500, 1500, 1500]
        self._serial_write_lock = threading.Lock()
        self.settings = load_hover_settings(settings_path=settings_path, logger=self.logger)
        self.TARGET_MM = int(round(self.settings["height_cm"] * 10))
        self.HOLD_SECONDS = float(self.settings["hold_seconds"])
        self.LIFTOFF_TIMEOUT = float(self.settings["liftoff_timeout_seconds"])
        self.max_hover_seconds = float(self.settings["max_hover_seconds"])
        self.spool_ramp_seconds = float(self.settings["spool_ramp_seconds"])
        self.landing_ramp_seconds = float(self.settings["landing_ramp_seconds"])
        self.ground_proximity_max_mm = int(round(self.settings["ground_proximity_max_cm"] * 10))
        self.max_valid_distance_mm = float(self.settings["max_valid_distance_mm"])
        self.MIN_VALID_MM = int(round(self.settings["min_valid_distance_mm"]))
        self.ground_baseline_margin_mm = int(round(self.settings["ground_baseline_margin_cm"] * 10))
        self._distance_invalid_count = 0
        self.ground_baseline_mm = None

    def _setup_logging(self):
        logs_dir = Path(__file__).parent / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        log_path = logs_dir / f"test_hover_{ts}.log"
        self.log_file = log_path
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(message)s")
        handler.setFormatter(formatter)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            self.logger.addHandler(handler)
        else:
            self.logger.handlers = [handler]
        self.logger.propagate = False

    def _log(self, **kwargs):
        record = {"timestamp": time.time(), **kwargs}
        self.logger.info(json.dumps(record, sort_keys=True))

    def log_event(self, message, **kwargs):
        self._log(event=message, **kwargs)

    def run(self):
        self.log_event("initialising", port=self.port, baud=self.baud)
        self.log_event("settings_loaded", settings=self.settings, target_mm=self.TARGET_MM)
        try:
            ser = serial.Serial(self.port, self.baud, timeout=0.01, write_timeout=0.1)
        except serial.SerialException as exc:
            self.log_event("serial_open_failed", error=str(exc))
            raise

        with ser:
            self.serial = ser
            self.rc = RcStreamer(ser, write_lock=self._serial_write_lock)
            self.msp = MSPClient(ser, write_lock=self._serial_write_lock)
            self.telemetry = TelemetrySampler(self.msp)
            self.rc.start()
            try:
                initial_distance = self._await_rangefinder_ready()
                if initial_distance is None:
                    raise RuntimeError("MSP rangefinder did not provide data during startup")
                if initial_distance > self.ground_proximity_max_mm:
                    self.log_event(
                        "ground_check_warning",
                        distance_mm=initial_distance,
                        expected_max_mm=self.ground_proximity_max_mm,
                    )
                self.ground_baseline_mm = initial_distance
                baseline_floor = max(5, self.ground_baseline_mm - self.ground_baseline_margin_mm)
                if baseline_floor < self.MIN_VALID_MM:
                    self.log_event(
                        "adjusting_min_valid",
                        previous_min_mm=self.MIN_VALID_MM,
                        new_min_mm=int(baseline_floor),
                        baseline_mm=self.ground_baseline_mm,
                    )
                    self.MIN_VALID_MM = int(baseline_floor)
                self.log_event(
                    "rangefinder_ready",
                    distance_mm=initial_distance,
                    ground_baseline_mm=self.ground_baseline_mm,
                    min_valid_mm=self.MIN_VALID_MM,
                )

                self._hover_sequence()
            finally:
                try:
                    self._safe_disarm()
                finally:
                    self.rc.stop()

    def _await_rangefinder_ready(self, timeout=6.0, required_samples=3):
        samples = []
        deadline = time.time() + timeout
        last_log = 0.0
        while time.time() < deadline:
            telemetry = self.telemetry.poll()
            distance = self.telemetry.get_rangefinder_mm()
            if distance is None:
                alt = telemetry.get("altitude")
                if alt and alt.get("altitude_raw") is not None:
                    distance = int(alt["altitude_raw"])
            sanitized = self._sanitize_distance(distance, allow_ground=True)
            if sanitized is not None:
                samples.append(sanitized)
                if len(samples) >= required_samples:
                    avg = sum(samples[-required_samples:]) / required_samples
                    return int(round(avg))
            else:
                now = time.time()
                if now - last_log > 0.5:
                    self.log_event("rangefinder_wait", samples=len(samples))
                    last_log = now
            time.sleep(0.05)
        return None

    def _hover_sequence(self):
        NEUTRAL = self._frame(self.IDLE_THROTTLE)
        STICK_ARM = self._frame(self.IDLE_THROTTLE, yaw=2000)
        ARMED_IDLE = self._frame(self.IDLE_THROTTLE)

        self.rc.set(NEUTRAL)
        self.log_event("waiting_for_ready")
        ready = self._wait_for_ready(timeout=12.0)
        if not ready:
            self.log_event("ready_timeout", warning="proceeding with caution")

        self._log_sample(phase="PREARM", throttle=self.IDLE_THROTTLE)

        self.log_event("arming")
        self.rc.set(STICK_ARM)
        time.sleep(0.7)
        self.rc.set(ARMED_IDLE)
        time.sleep(0.3)

        flags = self._latest_flags()
        if flags and "MOTOR_PROTOCOL" in flags:
            raise RuntimeError(f"Post-arm flag indicates motor protocol issue: {flags}")

        self.log_event("spooling", throttle=self.SPOOL_THROTTLE, duration_s=self.spool_ramp_seconds)
        self._ramp_throttle(ARMED_IDLE, target=self.SPOOL_THROTTLE, duration=self.spool_ramp_seconds)

        self.log_event("liftoff_sequence")
        self._liftoff_and_hold()

    def _wait_for_ready(self, timeout=12.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            status = self.telemetry.poll().get("status_ex")
            if status is None:
                time.sleep(0.2)
                continue
            flags = status.get("arming_flag_names", [])
            blocking = set(flags) - {"MSP", "CLI", "CMS_MENU", "OSD_MENU", "BOOTGRACE"}
            if not blocking:
                return True
            self.log_event("waiting_flags", flags=list(blocking))
            time.sleep(0.3)
        return False

    def _latest_flags(self):
        telem = self.telemetry.poll().get("status_ex")
        if telem:
            return telem.get("arming_flag_names", [])
        return []

    def _ramp_throttle(self, base_frame, target, duration=1.5):
        if duration <= 0:
            frame = base_frame.copy()
            frame[2] = max(self.IDLE_THROTTLE, int(target))
            self.rc.set(frame)
            self._log_sample(phase="SPOOL", throttle=frame[2], telemetry=self.telemetry.poll())
            return
        current = base_frame[2]
        steps = max(10, int(duration * 20))
        step_sleep = max(0.0, duration / steps)
        increment = (target - current) / steps
        for _ in range(steps):
            current = max(self.IDLE_THROTTLE, min(target, current + increment))
            frame = base_frame.copy()
            frame[2] = int(current)
            self.rc.set(frame)
            self._log_sample(phase="SPOOL", throttle=int(current), telemetry=self.telemetry.poll())
            time.sleep(step_sleep)

    def _liftoff_and_hold(self):
        throttle = self.SPOOL_THROTTLE
        integral = 0.0
        last_valid = time.time()
        liftoff_detected = False
        hold_start = None
        loop_period = 1.0 / self.LOOP_HZ
        start_time = time.time()
        hover_baseline = self.SPOOL_THROTTLE + 30
        aux = self._aux_default
        yaw = 1500
        prev_distance = None
        missing_telem = 0
        fallback_reported = False

        while True:
            loop_begin = time.time()
            telemetry = self.telemetry.poll() or {}
            if telemetry:
                missing_telem = 0
            else:
                missing_telem += 1
                if missing_telem % self.LOOP_HZ == 0:
                    self.log_event("telemetry_unavailable", seconds_without=missing_telem / self.LOOP_HZ)
            raw_distance, distance_source = self._current_distance_mm()
            distance = self._sanitize_distance(raw_distance)
            now = time.time()

            if distance_source != "rangefinder" and distance_source is not None and not fallback_reported:
                self.log_event("rangefinder_fallback", source=distance_source)
                fallback_reported = True

            if distance is not None:
                if prev_distance is not None and abs(distance - prev_distance) > 400:
                    self.log_event(
                        "distance_spike",
                        previous_mm=prev_distance,
                        current_mm=distance,
                        raw_mm=raw_distance,
                        source=distance_source,
                    )
                    distance = prev_distance
                else:
                    prev_distance = distance
                last_valid = now

            if now - last_valid > self.MAX_SENSOR_GAP:
                self.log_event("sensor_lost", action="initiating_landing")
                break

            if distance is None:
                throttle = min(self.MAX_ASCENT_THROTTLE, throttle + 4)
            elif not liftoff_detected:
                throttle = min(self.MAX_ASCENT_THROTTLE, throttle + 3)
                if distance >= self.LIFTOFF_DETECT_MM:
                    liftoff_detected = True
                    integral = 0.0
                    hover_baseline = max(throttle, self.SPOOL_THROTTLE + 20)
            else:
                error = self.TARGET_MM - distance
                kp = 0.18
                ki = 0.0008
                integral = max(-4000.0, min(4000.0, integral + error * loop_period))
                throttle = hover_baseline + kp * error + ki * integral
                throttle = max(self.SPOOL_THROTTLE - 40, min(self.MAX_HOVER_THROTTLE, int(throttle)))

                if abs(error) <= self.TOLERANCE_MM and hold_start is None and liftoff_detected:
                    hold_start = now

            throttle = max(self.IDLE_THROTTLE + 20, min(self.MAX_HOVER_THROTTLE, int(throttle)))
            frame = self._frame(throttle, yaw=yaw, aux=aux)
            self.rc.set(frame)

            phase = "HOLD" if hold_start else ("LIFTOFF" if liftoff_detected else "ASCENT")
            self._log_sample(
                phase=phase,
                throttle=throttle,
                distance_mm=distance,
                telemetry=telemetry,
                distance_source=distance_source,
            )

            if liftoff_detected and now - start_time > self.LIFTOFF_TIMEOUT and hold_start is None:
                self.log_event("liftoff_timeout", action="landing")
                break

            if hold_start and (now - hold_start) >= self.HOLD_SECONDS:
                self.log_event("hold_complete")
                break

            if now - start_time >= self.max_hover_seconds:
                self.log_event("hover_timeout", elapsed=now - start_time, action="landing")
                break

            if telemetry.get("status_ex"):
                flags = telemetry["status_ex"].get("arming_flag_names", [])
                if "FAILSAFE" in flags or "RUNAWAY_TAKEOFF" in flags:
                    self.log_event("failsafe_flag", flags=flags)
                    break

            elapsed = time.time() - loop_begin
            if elapsed < loop_period:
                time.sleep(loop_period - elapsed)

        last_frame = self._frame(throttle, yaw=yaw, aux=aux)
        self._landing(last_frame)

    def _landing(self, frame):
        throttle = frame[2]
        phase = "LANDING"
        descent_time = max(0.0, float(self.landing_ramp_seconds))
        self.log_event("landing_sequence", duration_s=descent_time)
        if descent_time <= 0:
            frame = frame.copy()
            frame[2] = self.IDLE_THROTTLE
            self.rc.set(frame)
            self._log_sample(phase=phase, throttle=self.IDLE_THROTTLE, telemetry=self.telemetry.poll() or {})
            time.sleep(0.3)
            return
        steps = max(1, int(self.LOOP_HZ * descent_time))
        decrement = max(1, (throttle - (self.IDLE_THROTTLE + 20)) // steps)
        for _ in range(steps):
            throttle = max(self.IDLE_THROTTLE, throttle - decrement)
            frame = frame.copy()
            frame[2] = throttle
            self.rc.set(frame)
            telemetry = self.telemetry.poll() or {}
            self._log_sample(phase=phase, throttle=throttle, telemetry=telemetry)
            time.sleep(1.0 / self.LOOP_HZ)
        frame = frame.copy()
        frame[2] = self.IDLE_THROTTLE
        self.rc.set(frame)
        self._log_sample(phase=phase, throttle=self.IDLE_THROTTLE, telemetry=self.telemetry.poll() or {})
        time.sleep(0.3)

    def _safe_disarm(self):
        if self.rc is None:
            return
        YAW_LEFT = 1000
        idle = self._frame(self.IDLE_THROTTLE)
        self.rc.set(idle)
        time.sleep(0.2)
        self.rc.set(self._frame(self.IDLE_THROTTLE, yaw=YAW_LEFT))
        time.sleep(0.7)
        neutral = self._frame(self.IDLE_THROTTLE)
        self.rc.set(neutral)
        time.sleep(0.3)
        self._log_sample(phase="DISARMED", throttle=self.IDLE_THROTTLE)

    def _frame(self, throttle, yaw=1500, aux=None):
        if aux is None:
            aux = self._aux_default
        values = list(aux)
        if len(values) < 4:
            values.extend([1500] * (4 - len(values)))
        return [1500, 1500, int(throttle), int(yaw), *values[:4]]

    def _register_bad_distance(self, raw):
        self._distance_invalid_count += 1
        if self._distance_invalid_count <= 5 or self._distance_invalid_count % 20 == 0:
            self.log_event("range_invalid", raw_mm=raw)

    def _current_distance_mm(self):
        range_mm = self.telemetry.get_rangefinder_mm()
        if range_mm is not None:
            return range_mm, "rangefinder"
        alt_mm = self.telemetry.get_altitude_mm()
        if alt_mm is not None:
            return alt_mm, "altitude"
        return None, None

    def _sanitize_distance(self, distance, allow_ground=False):
        if distance is None:
            return None
        if distance <= 0:
            self._register_bad_distance(distance)
            return None
        baseline_guard = False
        if self.ground_baseline_mm is not None:
            lower = self.ground_baseline_mm - self.ground_baseline_margin_mm
            upper = self.ground_baseline_mm + self.ground_baseline_margin_mm
            if lower <= distance <= upper:
                baseline_guard = True
                distance = max(distance, self.ground_baseline_mm)
        if not allow_ground and distance <= self.MIN_VALID_MM and not baseline_guard:
            self._register_bad_distance(distance)
            return None
        if distance > self.max_valid_distance_mm:
            self._register_bad_distance(distance)
            return None
        self._distance_invalid_count = 0
        return int(distance)

    def _log_sample(self, phase, throttle, distance_mm=None, telemetry=None, distance_source=None):
        sample = {
            "phase": phase,
            "throttle": throttle,
        }
        if distance_mm is not None:
            sample["distance_mm"] = distance_mm
        if distance_source is not None:
            sample["distance_source"] = distance_source
        if telemetry is not None:
            sample["telemetry"] = telemetry
        self._log(**sample)


def main():
    controller = HoverController()
    try:
        controller.run()
    except Exception as exc:
        logging.basicConfig(level=logging.ERROR)
        logging.error("Hover test aborted: %s", exc)
        raise


if __name__ == "__main__":
    main()
