#!/usr/bin/env python3
# ov5647_90fps_video_plus_fullres_stills.py
#
# - Video: 640x480 @ 90 fps (lores), recorded to H.264 file
# - "Best sensor video" view: 1920x1080 (main) while recording
# - Stills: 2592x1944 JPEG every 1 second
#
# Requires: sudo apt install -y python3-picamera2 rpicam-apps ffmpeg
# (Picamera2 ships on modern Raspberry Pi OS Bookworm.)

import time, threading, signal, sys
from pathlib import Path
from picamera2 import Picamera2
from picamera2.encoders import H264Encoder
from picamera2.outputs import FileOutput

# ----- settings you asked for -----
VIDEO_LORES_SIZE = (640, 480)        # for 90 fps
VIDEO_MAIN_SIZE  = (1920, 1080)      # “beste Auflösung des Sensors: 1080p” for the main view
VIDEO_FPS        = 90
STILL_SIZE       = (2592, 1944)      # full OV5647 stills
STILL_INTERVAL_S = 1.0
VIDEO_OUT        = "video_640x480_90fps.h264"
STILLS_DIR       = Path("stills")

# Create output dir
STILLS_DIR.mkdir(parents=True, exist_ok=True)

picam2 = Picamera2()

# Configure a video mode with *two* streams:
#  - main: 1080p (good-looking view / preview)
#  - lores: 640x480 (used for high-FPS recording)
video_config = picam2.create_video_configuration(
    main={"size": VIDEO_MAIN_SIZE, "format": "XBGR8888"},
    lores={"size": VIDEO_LORES_SIZE, "format": "YUV420"},
    controls={"FrameRate": VIDEO_FPS},
)
picam2.configure(video_config)

# Prepare encoder and start recording the *lores* stream at 90 fps
encoder = H264Encoder(bitrate=4_000_000)
picam2.start_recording(encoder, FileOutput(VIDEO_OUT), name="lores")

# Prepare a full-res still configuration
still_config = picam2.create_still_configuration(
    main={"size": STILL_SIZE, "format": "BGR888"},  # JPEG produced automatically
    buffer_count=2
)

# Background worker to capture a full-res still every 1 second
stop_flag = False

def still_worker():
    next_time = time.time() + STILL_INTERVAL_S
    idx = 0
    while not stop_flag:
        now = time.time()
        if now >= next_time:
            filename = STILLS_DIR / f"img_{int(now*1000)}.jpg"
            # This switches to the still config, captures, then returns to the video config.
            # There will be a very brief hiccup in the video stream during each still capture.
            picam2.switch_mode_and_capture_file(still_config, str(filename))
            idx += 1
            next_time += STILL_INTERVAL_S
        else:
            time.sleep(0.005)

t = threading.Thread(target=still_worker, daemon=True)
t.start()

def shutdown(*_):
    global stop_flag
    stop_flag = True
    t.join(timeout=1.0)
    try:
        picam2.stop_recording()
    finally:
        picam2.close()
    sys.exit(0)

signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

print("Recording 90 fps lores video to:", VIDEO_OUT)
print("Saving 2592x1944 JPEG stills to:", STILLS_DIR.resolve())
print("Press Ctrl+C to stop.")
picam2.start()  # start the camera pipeline
while True:
    time.sleep(1)

