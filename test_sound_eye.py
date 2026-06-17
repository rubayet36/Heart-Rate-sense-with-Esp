#!/usr/bin/env python3
"""
test_sound_eye.py
─────────────────
Diagnostics utility to verify:
1. KY-037 Sound Sensor digital signal triggers
2. Pi Camera eye aspect ratio (EAR) tracking (Open vs Closed)

Usage:
    python3 test_sound_eye.py
"""

import time
import sys
import os
import cv2
import numpy as np

# Load local configurations
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

print("\n" + "─"*55)
print("  KY-037 Sound Sensor & Eye Tracking Diagnostic Test")
print("─"*55 + "\n")

# ── 1. Sound Sensor Init ──────────────────────────────────────────────────────
print("🔊 Step 1: Initializing Sound Sensor on GPIO %d..." % config.SOUND_PIN)
gpio_sound = None
try:
    from gpiozero import DigitalInputDevice
    gpio_sound = DigitalInputDevice(config.SOUND_PIN, pull_up=True)
    
    sound_triggers = 0
    def on_sound():
        global sound_triggers
        sound_triggers += 1
        print("   [SOUND EVENT] 🟡 Sound Triggered! (Total count: %d)" % sound_triggers)

    gpio_sound.when_activated = on_sound
    print("✅ Sound sensor initialized. (DO pulls LOW on sound)")
except Exception as e:
    print("❌ Failed to initialize sound sensor: %s" % e)
    print("   Running sound test in simulation mode.")

# ── 2. Eye Landmark Tracking Init ─────────────────────────────────────────────
print("\n👁️ Step 2: Initializing Face Recognition & Landmarks...")
try:
    import face_recognition as fr
    print("✅ face_recognition library imported successfully.")
except ImportError:
    print("❌ face_recognition library not found.")
    print("   Run: pip install face_recognition opencv-python-headless")
    sys.exit(1)

def calculate_ear(landmarks):
    left_eye = landmarks.get('left_eye')
    right_eye = landmarks.get('right_eye')
    if not left_eye or not right_eye:
        return None

    def eye_aspect_ratio(eye):
        a = np.linalg.norm(np.array(eye[1]) - np.array(eye[5]))
        b = np.linalg.norm(np.array(eye[2]) - np.array(eye[4]))
        c = np.linalg.norm(np.array(eye[0]) - np.array(eye[3]))
        return (a + b) / (2.0 * c)

    ear_left = eye_aspect_ratio(left_eye)
    ear_right = eye_aspect_ratio(right_eye)
    return (ear_left + ear_right) / 2.0

# ── 3. Start Camera ───────────────────────────────────────────────────────────
print("\n📷 Step 3: Opening camera feed...")
# Try Picamera2 first, fallback to USB VideoCapture
cam = None
cap = None
try:
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    print("✅ Pi Camera opened.")
except Exception:
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("✅ USB Camera opened.")
    else:
        print("❌ Could not open any camera.")
        sys.exit(1)

print("\n🚀 Step 4: Running Diagnostics...")
print("   - Look into the camera. You will see your EAR printed.")
print("   - Close your eyes for > 1.5 seconds to test distress signal.")
print("   - Make a loud sound (clap) to trigger the KY-037 sensor.")
print("   - Press Ctrl+C to exit.\n")

eyes_closed_start = 0.0

try:
    while True:
        # Grab frame
        rgb = None
        if cam:
            try:
                rgb = cam.capture_array()
            except:
                pass
        elif cap:
            ret, bgr = cap.read()
            if ret:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if rgb is None:
            time.sleep(0.05)
            continue

        # Face locations & landmarks
        locs = fr.face_locations(rgb, model="hog")
        if locs:
            landmarks_list = fr.face_landmarks(rgb, locs)
            for i, (top, right, bottom, left) in enumerate(locs):
                if i < len(landmarks_list):
                    landmarks = landmarks_list[i]
                    ear = calculate_ear(landmarks)
                    if ear is not None:
                        # Verify if face is inside target zone
                        face_center_x = left + (right - left) / 2
                        face_center_y = top + (bottom - top) / 2
                        in_zone = (config.ZONE_LEFT <= face_center_x <= config.ZONE_RIGHT) and (config.ZONE_TOP <= face_center_y <= config.ZONE_BOTTOM)
                        
                        closed = ear < config.EYES_CLOSED_THRESHOLD
                        
                        if closed:
                            if eyes_closed_start == 0.0:
                                eyes_closed_start = time.time()
                            duration = time.time() - eyes_closed_start
                            status = "CLOSED (%.1fs)" % duration
                            
                            if duration >= config.EYES_CLOSED_DURATION:
                                status += " 🚨 DISTRESS TRIGGERED!"
                        else:
                            eyes_closed_start = 0.0
                            status = "OPEN"
                            
                        zone_status = "INSIDE ZONE" if in_zone else "OUTSIDE ZONE"
                        print("\r[FACE DETECTED] EAR: %.3f | Status: %s | Zone: %s" % (ear, status, zone_status), end="", flush=True)
        else:
            eyes_closed_start = 0.0
            print("\r[SCANNING...] No face detected.                                      ", end="", flush=True)

        time.sleep(0.1)

except KeyboardInterrupt:
    print("\n\nTest stopped by user.")
finally:
    if cam:
        try: cam.stop(); cam.close()
        except: pass
    if cap:
        try: cap.release()
        except: pass
    print("Goodbye!")
