#!/usr/bin/env python3
"""
enrol_face.py
─────────────
One-time face enrollment script.
Captures your face from the camera and saves a 128-d embedding
to  known_faces/<name>.npy  so the gate can recognise you.

Usage:
    python3 enrol_face.py --name "Ahmed"
    python3 enrol_face.py --name "Sara"
    python3 enrol_face.py --list           # show enrolled users
    python3 enrol_face.py --delete "Sara"  # remove a user
    python3 enrol_face.py --usb            # use USB webcam instead of Pi Camera

Requirements:
    pip install face_recognition opencv-python
    (dlib is pulled automatically by face_recognition)
"""

import os
import sys
import time
import argparse
import numpy as np

KNOWN_FACES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_faces")
FRAME_WIDTH     = 640
FRAME_HEIGHT    = 480
CAPTURE_SECONDS = 6      # how long to collect face samples
MIN_SAMPLES     = 5      # minimum good samples needed
USE_PICAMERA2   = True   # set False if using USB webcam

# ── Colour codes for terminal ─────────────────────────────────────────────────
GRN = "\033[92m"; RED = "\033[91m"; YLW = "\033[93m"; RST = "\033[0m"; BLD = "\033[1m"

def banner():
    print(f"\n{BLD}{'─'*52}")
    print("  CSI Pulse — Face Enrolment Tool")
    print(f"{'─'*52}{RST}\n")

def list_enrolled():
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    files = [f for f in os.listdir(KNOWN_FACES_DIR) if f.endswith(".npy")]
    if not files:
        print(f"{YLW}No enrolled users found in '{KNOWN_FACES_DIR}'{RST}")
        return
    print(f"{BLD}Enrolled users:{RST}")
    for f in sorted(files):
        name = f[:-4]
        path = os.path.join(KNOWN_FACES_DIR, f)
        enc  = np.load(path)
        print(f"  ✅ {name}  ({enc.shape[0]} sample(s), saved: {path})")

def delete_user(name):
    path = os.path.join(KNOWN_FACES_DIR, f"{name}.npy")
    if os.path.exists(path):
        os.remove(path)
        print(f"{GRN}Deleted enrolment for '{name}'{RST}")
    else:
        print(f"{RED}No enrolment found for '{name}'{RST}")

# ── Core enrolment ────────────────────────────────────────────────────────────
def enrol(name: str, use_usb: bool = False):
    banner()

    try:
        import face_recognition
        import cv2
    except ImportError:
        print(f"{RED}ERROR: Required libraries missing.{RST}")
        print("Install them on your Raspberry Pi:")
        print("  pip install face_recognition opencv-python")
        sys.exit(1)

    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    save_path = os.path.join(KNOWN_FACES_DIR, f"{name}.npy")

    # Warn if overwriting
    if os.path.exists(save_path):
        ans = input(f"{YLW}'{name}' is already enrolled. Re-enrol? (y/N): {RST}").strip().lower()
        if ans != 'y':
            print("Cancelled.")
            return

    print(f"Enrolling: {BLD}{name}{RST}")
    print(f"Stand clearly in front of the camera.\n")

    # ── Open camera ──────────────────────────────────────────────────────────
    cam = None
    cap = None

    if not use_usb and USE_PICAMERA2:
        try:
            from picamera2 import Picamera2
            cam = Picamera2()
            cfg = cam.create_video_configuration(
                main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"}
            )
            cam.configure(cfg)
            cam.start()
            time.sleep(1.5)
            print("📷  Pi Camera started — warm-up complete\n")
        except Exception as e:
            print(f"{YLW}Pi Camera failed ({e}) — falling back to USB{RST}")
            cam = None

    if cam is None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print(f"{RED}Could not open any camera. Check connections.{RST}")
            sys.exit(1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        print("📷  USB webcam started\n")

    # ── Capture loop ─────────────────────────────────────────────────────────
    embeddings = []
    start_time = time.time()
    last_print = 0

    print(f"Capturing for {CAPTURE_SECONDS} seconds…")
    print("  ✅ = face found   ⚠ = no face   Keep face centred!\n")

    while time.time() - start_time < CAPTURE_SECONDS:
        # Grab frame
        if cam is not None:
            rgb = cam.capture_array()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            ret, bgr = cap.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Detect face locations (use 'cnn' on GPU, 'hog' on CPU/Pi)
        locs = face_recognition.face_locations(rgb, model="hog")

        elapsed = time.time() - start_time
        bar_done = int((elapsed / CAPTURE_SECONDS) * 30)
        bar = f"[{'█'*bar_done}{'░'*(30-bar_done)}]"

        if len(locs) == 1:
            enc = face_recognition.face_encodings(rgb, locs)[0]
            embeddings.append(enc)
            sym = f"{GRN}✅{RST}"
        elif len(locs) == 0:
            sym = f"{YLW}⚠ no face{RST}"
        else:
            sym = f"{YLW}⚠ multiple faces — stay alone{RST}"

        # Print progress every 0.5 s
        if elapsed - last_print >= 0.5:
            print(f"\r  {bar}  {elapsed:.1f}s / {CAPTURE_SECONDS}s  {sym}  "
                  f"({len(embeddings)} samples)      ", end="", flush=True)
            last_print = elapsed

        time.sleep(0.15)

    print()  # newline after progress bar

    # ── Cleanup ──────────────────────────────────────────────────────────────
    if cam is not None:
        cam.stop(); cam.close()
    if cap is not None:
        cap.release()

    # ── Save or error ─────────────────────────────────────────────────────────
    if len(embeddings) < MIN_SAMPLES:
        print(f"\n{RED}ERROR: Only {len(embeddings)} face samples collected "
              f"(need ≥{MIN_SAMPLES}).{RST}")
        print("Tips:")
        print("  • Make sure your face is well-lit")
        print("  • Stay 30–80 cm from the camera")
        print("  • Look directly at the lens")
        sys.exit(1)

    # Average all captured embeddings → 1 robust embedding per person
    mean_enc = np.mean(embeddings, axis=0)
    np.save(save_path, mean_enc)

    print(f"\n{GRN}{BLD}✅ Enrolment successful!{RST}")
    print(f"   Name    : {name}")
    print(f"   Samples : {len(embeddings)}")
    print(f"   Saved   : {save_path}\n")
    print("You can now start the dashboard — this user will be recognised.")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Enrol a face for the CSI Pulse face-recognition gate"
    )
    parser.add_argument("--name",   type=str, help="Name to enrol (e.g. 'Ahmed')")
    parser.add_argument("--list",   action="store_true", help="List enrolled users")
    parser.add_argument("--delete", type=str, metavar="NAME", help="Remove an enrolled user")
    parser.add_argument("--usb",    action="store_true",  help="Use USB webcam instead of Pi Camera")
    args = parser.parse_args()

    if args.list:
        list_enrolled()
    elif args.delete:
        delete_user(args.delete)
    elif args.name:
        enrol(args.name, use_usb=args.usb)
    else:
        parser.print_help()
        print(f"\n{YLW}Tip: run  python3 enrol_face.py --name \"YourName\"{RST}")
