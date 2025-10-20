#!/usr/bin/env python3
"""
Automated hover test using Betaflight MSP control and a VL53L1X ToF rangefinder.

Sequence:
 1. Pre-flight checks for flight controller readiness and range sensor availability.
 2. Stick-arm using RC channel commands streamed over MSP_SET_RAW_RC.
 3. Gentle throttle ramp until liftoff detected from the range sensor.
 4. Altitude hold around 1000 mm using a simple PI controller for 30 seconds.
 5. Controlled landing with throttle ramp-down and disarm gesture.

All MSP telemetry responses and controller state samples are persisted as JSON lines
in a timestamped log file under ./logs for post-flight analysis.
"""

import json
import logging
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


def frame_for(ch8):
    payload = struct.pack("<8H", *ch8)
    size = len(payload)
    chk = size ^ MSP_SET_RAW_RC
    for b in payload:
        chk ^= b
    return b"$M<" + bytes([size, MSP_SET_RAW_RC]) + payload + bytes([chk])


def send_msp(ser, cmd, payload=b""):
    size = len(payload)
    chk = size ^ cmd
    for b in payload:
        chk ^= b
    ser.write(b"$M<" + bytes([size, cmd]) + payload + bytes([chk]))


def decode_flags(bits):
    return [name for i, name in enumerate(FLAG_NAMES) if bits is not None and (bits >> i) & 1 and i < len(FLAG_NAMES)]


class RcStreamer:
    def __init__(self, ser, hz=SEND_HZ):
        self.ser = ser
        self.period = 1.0 / hz
        self._lock = threading.Lock()
        self._frame = frame_for([1500, 1500, 900, 1500, 1500, 1500, 1500, 1500])
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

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
                self.ser.write(frame)
            except Exception:
                pass
            next_t += self.period
            sleep = next_t - time.monotonic()
            time.sleep(sleep if sleep > 0 else 0)


class MSPClient:
    def __init__(self, ser):
        self.ser = ser
        self._buf = bytearray()
        self._lock = threading.Lock()

    def request(self, cmd, payload=b"", timeout=0.25):
        with self._lock:
            send_msp(self.ser, cmd, payload)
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

    def _maybe_extract(self, desired_cmd):
        while True:
            start = self._buf.find(b"$M>")
            if start < 0:
                if len(self._buf) > 512:
                    del self._buf[:-4]
                return None
            if len(self._buf) < start + 5:
                return None
            size = self._buf[start + 3]
            total_len = start + 5 + size + 1
            if len(self._buf) < total_len:
                return None
            cmd = self._buf[start + 4]
            payload = bytes(self._buf[start + 5 : start + 5 + size])
            checksum = self._buf[start + 5 + size]
            chk = size ^ cmd
            for b in payload:
                chk ^= b
            del self._buf[:total_len]
            if chk != checksum:
                continue
            if cmd == desired_cmd:
                return payload
            # unexpected command, ignore but keep returning to loop


class TelemetrySampler:
    CMDS = [MSP_STATUS_EX, MSP_ATTITUDE, MSP_ALTITUDE, MSP_ANALOG]

    def __init__(self, client):
        self.client = client
        self.last = {}
        self._idx = 0

    def poll(self):
        cmd = self.CMDS[self._idx]
        payload = self.client.request(cmd)
        if payload is not None:
            if cmd == MSP_STATUS_EX:
                self.last["status_ex"] = self._parse_status(payload)
            elif cmd == MSP_ATTITUDE:
                self.last["attitude"] = self._parse_attitude(payload)
            elif cmd == MSP_ALTITUDE:
                self.last["altitude"] = self._parse_altitude(payload)
            elif cmd == MSP_ANALOG:
                self.last["analog"] = self._parse_analog(payload)
        self._idx = (self._idx + 1) % len(self.CMDS)
        return self.last.copy()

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


class RangeSensor:
    def __init__(self, i2c_bus=1, address=0x29):
        self._sensor = None
        self._mode = None
        self._i2c = None
        self._init_sensor(i2c_bus, address)

    def _init_sensor(self, i2c_bus, address):
        try:
            from vl53l1x import VL53L1X

            sensor = VL53L1X(i2c_bus=i2c_bus, i2c_address=address)
            sensor.open()
            sensor.start_ranging(1)
            self._sensor = sensor
            self._mode = "vl53l1x"
            return
        except Exception:
            pass

        try:
            import board
            import busio
            from adafruit_vl53l1x import VL53L1X as AdafruitVL53L1X

            i2c = busio.I2C(board.SCL, board.SDA)
            start = time.time()
            while not i2c.try_lock():
                if time.time() - start > 1.0:
                    raise RuntimeError("Unable to lock I2C bus for VL53L1X")
                time.sleep(0.01)
            sensor = AdafruitVL53L1X(i2c)
            sensor.distance_mode = 1
            sensor.start_ranging()
            self._sensor = sensor
            self._mode = "adafruit"
            self._i2c = i2c
            return
        except Exception as exc:
            raise RuntimeError(
                "Unable to initialise VL53L1X sensor. Install either 'vl53l1x' or 'adafruit-circuitpython-vl53l1x' packages and check wiring."
            ) from exc

    def read_mm(self):
        if self._mode == "vl53l1x":
            distance = self._sensor.get_distance()
            if distance is None or distance <= 0:
                return None
            return int(distance)
        if self._mode == "adafruit":
            distance = self._sensor.distance
            if distance is None or distance <= 0:
                return None
            return int(distance)
        return None

    def stop(self):
        if self._mode == "vl53l1x" and self._sensor is not None:
            try:
                self._sensor.stop_ranging()
            except Exception:
                pass
            try:
                self._sensor.close()
            except Exception:
                pass
        elif self._mode == "adafruit" and self._sensor is not None:
            try:
                self._sensor.stop_ranging()
            except Exception:
                pass
            if self._i2c is not None:
                try:
                    self._i2c.unlock()
                except Exception:
                    pass

    @property
    def mode(self):
        return self._mode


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

    def __init__(self, port=PORT, baud=BAUD):
        self.port = port
        self.baud = baud
        self.logger = logging.getLogger("test_hover")
        self.serial = None
        self.rc = None
        self.msp = None
        self.telemetry = None
        self.sensor = RangeSensor()
        self.log_file = None
        self._setup_logging()
        self._aux_default = [1500, 1500, 1500, 1500]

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
        try:
            initial_distance = self.sensor.read_mm()
            if initial_distance is None or initial_distance < self.MIN_VALID_MM:
                attempts = 0
                while attempts < 20 and (initial_distance is None):
                    time.sleep(0.1)
                    initial_distance = self.sensor.read_mm()
                    attempts += 1
                if initial_distance is None:
                    raise RuntimeError("VL53L1X did not provide valid readings during startup")
            self.log_event("sensor_ready", distance_mm=initial_distance, driver=self.sensor.mode)

            with serial.Serial(self.port, self.baud, timeout=0.01, write_timeout=0.1) as ser:
                self.serial = ser
                self.rc = RcStreamer(ser)
                self.msp = MSPClient(ser)
                self.telemetry = TelemetrySampler(self.msp)
                self.rc.start()
                try:
                    self._hover_sequence()
                finally:
                    try:
                        self._safe_disarm()
                    finally:
                        self.rc.stop()
        finally:
            self.sensor.stop()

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

        self.log_event("spooling", throttle=self.SPOOL_THROTTLE)
        self._ramp_throttle(ARMED_IDLE, target=self.SPOOL_THROTTLE, duration=2.0)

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
        current = base_frame[2]
        steps = max(10, int(duration * 20))
        increment = (target - current) / steps
        for i in range(steps):
            current = max(self.IDLE_THROTTLE, min(target, current + increment))
            frame = base_frame.copy()
            frame[2] = int(current)
            self.rc.set(frame)
            self._log_sample(phase="SPOOL", throttle=int(current), telemetry=self.telemetry.poll())
            time.sleep(duration / steps)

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

        while True:
            loop_begin = time.time()
            telemetry = self.telemetry.poll()
            distance = self.sensor.read_mm()
            now = time.time()

            if distance is not None and distance > self.MIN_VALID_MM:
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
            self._log_sample(phase=phase, throttle=throttle, distance_mm=distance, telemetry=telemetry)

            if liftoff_detected and now - start_time > self.LIFTOFF_TIMEOUT and hold_start is None:
                self.log_event("liftoff_timeout", action="landing")
                break

            if hold_start and (now - hold_start) >= self.HOLD_SECONDS:
                self.log_event("hold_complete")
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
        descent_time = 4.0
        steps = int(self.LOOP_HZ * descent_time)
        decrement = max(1, (throttle - (self.IDLE_THROTTLE + 20)) // max(1, steps))
        for _ in range(steps):
            throttle = max(self.IDLE_THROTTLE, throttle - decrement)
            frame = frame.copy()
            frame[2] = throttle
            self.rc.set(frame)
            telemetry = self.telemetry.poll()
            self._log_sample(phase=phase, throttle=throttle, telemetry=telemetry)
            time.sleep(1.0 / self.LOOP_HZ)
        frame = frame.copy()
        frame[2] = self.IDLE_THROTTLE
        self.rc.set(frame)
        self._log_sample(phase=phase, throttle=self.IDLE_THROTTLE, telemetry=self.telemetry.poll())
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

    def _log_sample(self, phase, throttle, distance_mm=None, telemetry=None):
        sample = {
            "phase": phase,
            "throttle": throttle,
        }
        if distance_mm is not None:
            sample["distance_mm"] = distance_mm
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
