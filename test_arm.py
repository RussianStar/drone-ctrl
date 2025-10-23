#!/usr/bin/env python3
# bf_msp_stick_arm_softstart.py
import serial, struct, time, threading

PORT="/dev/serial0"; BAUD=115200
SEND_HZ=100
MSP_STATUS_EX=150
MSP_SET_RAW_RC=200

# Channel order for Betaflight AETR1234: CH1..CH8 = [Roll, Pitch, Throttle, Yaw, AUX1, AUX2, AUX3, AUX4]
def frame_for(ch8):
    payload = struct.pack("<8H", *ch8)
    size=len(payload); chk=size ^ MSP_SET_RAW_RC
    for b in payload: chk ^= b
    return b"$M<"+bytes([size,MSP_SET_RAW_RC])+payload+bytes([chk])

def send_msp(ser, cmd, payload=b""):
    size=len(payload); chk=size ^ cmd
    for b in payload: chk ^= b
    ser.write(b"$M<"+bytes([size,cmd])+payload+bytes([chk]))

def read_status_flags(ser, timeout=0.35):
    send_msp(ser, MSP_STATUS_EX)
    end=time.time()+timeout; buf=b""
    while time.time()<end:
        buf += ser.read(192)
        i = buf.find(b"$M>")
        if i>=0 and len(buf)>=i+6:
            size=buf[i+3]; cmd=buf[i+4]; endi=i+5+size+1
            if len(buf)>=endi and cmd==MSP_STATUS_EX:
                p=buf[i+5:i+5+size]
                if len(p)>=22:
                    try:  # <HHIIBBII>
                        return struct.unpack("<HHIIBBII", p[:22])[-1]
                    except:
                        return int.from_bytes(p[18:22], "little")
        time.sleep(0.004)
    return None

FLAG_NAMES = [
 "ARM_SWITCH","FAILSAFE","RXLOSS","BADRX","BOXFAILSAFE","RUNAWAY_TAKEOFF",
 "THROTTLE","ANGLE","BOOTGRACE","NOPREARM","LOAD","CALIB","CLI",
 "CMS_MENU","OSD_MENU","BST","MSP","PARALYZE","GPS","RESCUE_SW",
 "RESCUE_THROTTLE","RPMFILTER","MOTOR_PROTOCOL","DSHOT_BITBANG",
 "ESC_SENSOR","HARDWARE_FAILURE","ANTIGRAVITY","ACRO_TRAINER","ARMING_DISABLED",
 "COMPASS_CAL","ACC_CAL","GYRO","BAT"
]
def decode(bits):
    return {name for i,name in enumerate(FLAG_NAMES) if bits is not None and (bits>>i)&1 and i<len(FLAG_NAMES)}

# --- Continuous RC sender -----------------------------------------------------
class RcStreamer:
    def __init__(self, ser, hz=SEND_HZ):
        self.ser=ser; self.period=1.0/hz
        self._lock=threading.Lock()
        self._frame=frame_for([1500,1500,900,1500,1500,1500,1500,1500])
        self._stop=threading.Event()
        self._th=threading.Thread(target=self._run, daemon=True)
    def start(self): self._th.start()
    def stop(self): self._stop.set(); self._th.join(timeout=1.0)
    def set(self, ch8):
        with self._lock: self._frame = frame_for(ch8)
    def _run(self):
        next_t = time.monotonic()
        while not self._stop.is_set():
            with self._lock: f = self._frame
            try: self.ser.write(f)
            except: pass
            next_t += self.period
            sleep = next_t - time.monotonic()
            time.sleep(sleep if sleep>0 else 0)

# --- Main control -------------------------------------------------------------
def main():
    # Stick positions (AETR):
    R=1500; P=1500; Y=1500; T_IDLE=900
    AUXMID=1500
    # Neutral (disarmed, no modes toggled)
    NEUTRAL = [R,P,T_IDLE,Y, AUXMID,AUXMID,AUXMID,AUXMID]

    # Stick arming gesture: throttle low + yaw right
    STICK_ARM = [R, P, T_IDLE, 2000, AUXMID,AUXMID,AUXMID,AUXMID]
    # Back to centered yaw while armed
    ARMED_IDLE = [R, P, T_IDLE, Y,   AUXMID,AUXMID,AUXMID,AUXMID]

    # Soft-start throttle ramp (adjust end value if you want more/less spin)
    def ramp_vals(end=1100, steps=20):
        start=T_IDLE; step=max(1,(end-start)//steps)
        v=start
        vals=[]
        while v<end: vals.append(v); v+=step
        vals.append(end)
        return vals

    with serial.Serial(PORT, BAUD, timeout=0, write_timeout=0.1) as ser:
        tx = RcStreamer(ser); tx.start()
        try:
            tx.set(NEUTRAL)
            # Wait for startup flags and ESC beeps to settle
            t0=time.time(); ready=False
            while time.time()-t0 < 12.0:
                f=decode(read_status_flags(ser))
                if not f: ready=True; break
                # Allow benign flags that don't block pre-arm monitoring
                if f - {"MSP","CLI","CMS_MENU","OSD_MENU","BOOTGRACE"} == set():
                    # treat as nearly ready; give it a little more time
                    time.sleep(0.3)
                else:
                    time.sleep(0.3)
            if not ready:
                print("Not fully ready yet; proceeding carefully anyway.")

            # ---- Stick arm (mimics your radio) ----
            tx.set(STICK_ARM); time.sleep(0.7)   # hold yaw-right
            tx.set(ARMED_IDLE); time.sleep(0.25) # center yaw, stay armed idle

            # Check for post-arm blockers; if MOTOR_PROTOCOL pops, bail
            post = decode(read_status_flags(ser))
            if "MOTOR_PROTOCOL" in (post or set()):
                print("Post-arm blocker detected:", post)
                # Immediate disarm gesture (yaw left) to be safe
                tx.set([R,P,T_IDLE,1000, AUXMID,AUXMID,AUXMID,AUXMID]); time.sleep(0.7)
                tx.set(NEUTRAL); time.sleep(0.6)
                return

            # ---- Soft-start throttle ramp ----
            for v in ramp_vals(end=1100, steps=25):   # gentle to give RPM/bidir time if enabled
                tx.set([R,P,v,Y, AUXMID,AUXMID,AUXMID,AUXMID])
                time.sleep(0.04)  # ~25 Hz ramp steps while 100 Hz stream continues

            time.sleep(0.6)  # hold a moment at low spin

            # Back to idle while armed, then disarm (yaw-left gesture)
            tx.set(ARMED_IDLE); time.sleep(0.3)
            tx.set([R,P,T_IDLE,1000, AUXMID,AUXMID,AUXMID,AUXMID]); time.sleep(0.7)  # disarm gesture
            tx.set(NEUTRAL); time.sleep(0.6)

        finally:
            tx.stop()

if __name__=="__main__":
    main()
