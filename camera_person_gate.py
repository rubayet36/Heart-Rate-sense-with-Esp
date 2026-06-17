#!/usr/bin/env python3
"""
camera_person_gate.py
─────────────────────
PIR-triggered face-recognition gate for CSI Pulse HR monitor.

EXACT FLOW:
  1. System starts → camera is OFF, HR is OFF
  2. HC-SR501 detects motion → camera turns ON
  3. Camera scans face:
       ├── Known face (Ahmed/Sara) → HR turns ON, stays ON while face visible
       └── Unknown / no face      → HR stays OFF
  4. No motion for PERSON_TIMEOUT seconds → camera turns OFF, HR turns OFF

GPIO:
    HC-SR501 VCC → Pin 2  (5V)
    HC-SR501 OUT → Pin 11 (GPIO 17 BCM)
    HC-SR501 GND → Pin 6  (GND)
"""

import os, time, threading, logging
from collections import deque
import numpy as np
import config

# ── Configuration ──────────────────────────────────────────────────────────────
PIR_PIN          = config.PIR_PIN
SERVO_PIN        = config.SERVO_PIN
PERSON_TIMEOUT   = 30      # seconds after last PIR trigger before camera turns OFF
USE_PICAMERA2    = True    # True = Pi Camera; False = USB webcam
CAMERA_INDEX     = 0
FRAME_WIDTH      = 640
FRAME_HEIGHT     = 480
STREAM_FPS       = 10
DETECT_EVERY     = 0.25     # run face recognition every N seconds
MATCH_TOLERANCE  = 0.55    # 0.45=strict  0.55=balanced  0.65=lenient
KNOWN_FACES_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_faces")
# ───────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="[GATE %(levelname)s] %(message)s")
log = logging.getLogger("camera_gate")

# ── GPIO & Servo Setup for Pi 5 ───────────────────────────────────────────────
gpio_sensor = None
gpio_servo = None
gpio_sound = None

try:
    from gpiozero import AngularServo, DigitalInputDevice, DigitalOutputDevice
    # Use DigitalInputDevice with pull_up=False (enables BCM internal pull-down resistor)
    # to prevent floating pin values when the physical sensor is disconnected
    gpio_sensor = DigitalInputDevice(PIR_PIN, pull_up=False)
    gpio_servo = DigitalOutputDevice(SERVO_PIN)
    # KY-037 Sound Sensor: active-low (DO pulls to Ground when noise threshold exceeded)
    gpio_sound = DigitalInputDevice(config.SOUND_PIN, pull_up=True)
    log.info("Pi 5 GPIO Ready: PIR on GPIO %d, Servo on GPIO %d, Sound on GPIO %d", PIR_PIN, SERVO_PIN, config.SOUND_PIN)
except ImportError:
    log.warning("gpiozero not installed. Running in simulation mode (no hardware control).")
except Exception as e:
    log.warning("Could not initialize Pi 5 GPIO/Servo/Sound: %s. Running in simulation mode.", e)

# ── Shared state (read by dashboard.py) ───────────────────────────────────────
person_detected  = False   # True  = known face confirmed → HR ON
pir_triggered    = config.BYPASS_PIR   # starts as True when bypassing PIR
sound_triggered  = False   # True if sound was triggered recently
distress_active  = False   # True if eyes closed distress signal active
recognized_name  = ""      # name of recognised person ("" or "Unknown")
current_frame    = None    # latest JPEG bytes for MJPEG stream
_manual_detect   = False   # set by trigger_detect()

_gate_lock  = threading.Lock()
_frame_lock = threading.Lock()
_pir_event  = threading.Event()   # signals camera thread to wake up


def _set_state(person: bool, name: str = ""):
    global person_detected, recognized_name
    with _gate_lock:
        person_detected = person
        recognized_name = name



def _set_distress(active: bool):
    global distress_active
    with _gate_lock:
        distress_active = active
def _set_frame(jpeg_bytes: bytes):
    global current_frame
    with _frame_lock:
        current_frame = jpeg_bytes


def set_servo_angle(angle):
    if gpio_servo is None:
        return
    # Map angle (-90 to 90) to pulse width (0.5ms to 2.5ms)
    # pulse_width = 1.5ms + (angle / 90.0) * 1.0ms
    pulse_sec = 0.0015 + (angle / 90.0) * 0.0010
    period_sec = 0.020
    off_sec = period_sec - pulse_sec
    # Send ~15 pulses (takes ~0.3 seconds) to let the servo reach its target position
    for _ in range(15):
        gpio_servo.on()
        time.sleep(pulse_sec)
        gpio_servo.off()
        time.sleep(off_sec)


def trigger_detect():
    """Called by /api/detect to manually request a scan."""
    global _manual_detect
    _manual_detect = True


# ── Load enrolled faces ────────────────────────────────────────────────────────
def _load_known_faces():
    known_enc, known_names = [], []
    if not os.path.isdir(KNOWN_FACES_DIR):
        log.warning("known_faces/ not found — run: python3 enrol_face_web.py")
        return known_enc, known_names
    for fname in sorted(os.listdir(KNOWN_FACES_DIR)):
        if not fname.endswith(".npy"):
            continue
        try:
            enc = np.load(os.path.join(KNOWN_FACES_DIR, fname))
            known_enc.append(enc)
            known_names.append(fname[:-4])
            log.info("Loaded face: %s", fname[:-4])
        except Exception as e:
            log.warning("Could not load %s: %s", fname, e)
    if not known_enc:
        log.warning("No enrolled faces! Enrol via: python3 enrol_face_web.py")
    else:
        log.info("Enrolled: %s", ", ".join(known_names))
    return known_enc, known_names


# ── Eye Aspect Ratio Helper ───────────────────────────────────────────────────
def _calculate_ear(landmarks):
    left_eye = landmarks.get('left_eye')
    right_eye = landmarks.get('right_eye')
    if not left_eye or not right_eye:
        return None

    def eye_aspect_ratio(eye):
        # vertical distances (p1-p5, p2-p4)
        a = np.linalg.norm(np.array(eye[1]) - np.array(eye[5]))
        b = np.linalg.norm(np.array(eye[2]) - np.array(eye[4]))
        # horizontal distance (p0-p3)
        c = np.linalg.norm(np.array(eye[0]) - np.array(eye[3]))
        return (a + b) / (2.0 * c)

    ear_left = eye_aspect_ratio(left_eye)
    ear_right = eye_aspect_ratio(right_eye)
    return (ear_left + ear_right) / 2.0


# ── Face recognition ──────────────────────────────────────────────────────────
def _recognize(fr, rgb, known_enc, known_names):
    """Returns (is_known, name, boxes, eyes_closed)."""
    if not known_enc:
        return False, "Unknown", [], False
    locs = fr.face_locations(rgb, model="hog")
    if not locs:
        return False, "", [], False

    # Get landmarks for eye tracking
    try:
        landmarks_list = fr.face_landmarks(rgb, locs)
    except Exception as e:
        log.warning("Landmarks detection failed: %s", e)
        landmarks_list = []

    encs  = fr.face_encodings(rgb, locs)
    boxes = []
    any_known = False
    best_name = "Unknown"
    eyes_closed = False

    for i, (enc, (top, right, bottom, left)) in enumerate(zip(encs, locs)):
        # Check eye aspect ratio (EAR) first to adjust recognition tolerance if eyes are closed
        face_eyes_closed = False
        ear = None
        if i < len(landmarks_list):
            ear = _calculate_ear(landmarks_list[i])
            if ear is not None and ear < config.EYES_CLOSED_THRESHOLD:
                face_eyes_closed = True

        dists    = fr.face_distance(known_enc, enc)
        best_idx = int(np.argmin(dists))
        
        # If eyes are closed, features change and distance increases. Temporarily increase tolerance.
        tolerance = MATCH_TOLERANCE + 0.10 if face_eyes_closed else MATCH_TOLERANCE
        is_known = dists[best_idx] <= tolerance
        name = known_names[best_idx] if is_known else "Unknown"

        if is_known:
            any_known = True
            best_name = name
            eyes_closed = face_eyes_closed
            log.info("Recognised: %s (dist=%.3f, EAR=%.3f, closed=%s)", 
                     name, dists[best_idx], ear if ear is not None else 0.0, face_eyes_closed)
        else:
            log.info("Unknown face (dist=%.3f, EAR=%.3f, closed=%s)", 
                     dists[best_idx], ear if ear is not None else 0.0, face_eyes_closed)
        boxes.append((name, is_known, left, top, right - left, bottom - top, face_eyes_closed))

    return any_known, best_name if any_known else "Unknown", boxes, eyes_closed


def _draw_zone(img, cv2, left, top, right, bottom, color, face_in_zone=False):
    # Draw a thin dashed rectangle in the background
    gap = 8
    for x in range(left, right, gap * 2):
        cv2.line(img, (x, top), (min(x + gap, right), top), color, 1)
        cv2.line(img, (x, bottom), (min(x + gap, right), bottom), color, 1)
    for y in range(top, bottom, gap * 2):
        cv2.line(img, (left, y), (left, min(y + gap, bottom)), color, 1)
        cv2.line(img, (right, y), (right, min(y + gap, bottom)), color, 1)

    # Draw corner brackets
    d = 20  # length of corner bracket line
    # If face is in zone (HR active), thickness pulses
    if face_in_zone:
        import math
        t = 2 + int(abs(math.sin(time.time() * 6.0)) * 2.5)
    else:
        t = 2
        
    # Top-Left
    cv2.line(img, (left, top), (left + d, top), color, t)
    cv2.line(img, (left, top), (left, top + d), color, t)
    # Top-Right
    cv2.line(img, (right, top), (right - d, top), color, t)
    cv2.line(img, (right, top), (right, top + d), color, t)
    # Bottom-Left
    cv2.line(img, (left, bottom), (left + d, bottom), color, t)
    cv2.line(img, (left, bottom), (left, bottom - d), color, t)
    # Bottom-Right
    cv2.line(img, (right, bottom), (right - d, bottom), color, t)
    cv2.line(img, (right, bottom), (right, bottom - d), color, t)


# ── Frame annotator ───────────────────────────────────────────────────────────
def _annotate(cv2, bgr, boxes, is_known, name, camera_active, distress=False, face_in_zone=False):
    img = bgr.copy()
    h, w = img.shape[:2]

    if not camera_active:
        # Dark idle frame
        img[:] = (15, 15, 20)
        cv2.putText(img, "Waiting for motion/sound...",
                    (w//2 - 190, h//2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60,60,80), 2)
        cv2.putText(img, "PIR & KY-037 Sound idle",
                    (w//2 - 140, h//2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (45,45,60), 1)
    else:
        # Determine color and text based on face_in_zone status
        if face_in_zone:
            zone_color = (0, 220, 60)  # Green
            zone_txt = "✅ STAND BESIDE BOX — HR ACTIVE"
        else:
            zone_color = (0, 180, 255) # Amber/Yellow
            zone_txt = "📦 BOX ZONE — STAND BESIDE"

        _draw_zone(img, cv2, config.ZONE_LEFT, config.ZONE_TOP, config.ZONE_RIGHT, config.ZONE_BOTTOM, zone_color, face_in_zone=face_in_zone)
        
        cv2.putText(img, zone_txt, (config.ZONE_LEFT, config.ZONE_TOP - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, zone_color, 1, lineType=cv2.LINE_AA)


        for box in boxes:
            b_name, b_known, x, y, bw, bh, face_eyes_closed = box
            color = (0, 0, 255) if distress else ((0, 220, 60) if b_known else (60, 60, 255))
            cv2.rectangle(img, (x, y), (x+bw, y+bh), color, 2)
            
            # Show eye status in label
            eye_txt = "CLOSED" if face_eyes_closed else "OPEN"
            lbl = f"{b_name} (Eyes: {eye_txt})"
            
            (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = max(y - 10, 18)
            cv2.rectangle(img, (x, label_y-lh-6), (x+lw+8, label_y+4), color, -1)
            cv2.putText(img, lbl, (x+4, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

        if distress:
            border = (0, 0, 255)
            txt    = "🚨 EMERGENCY: DISTRESS GESTURE 🚨"
        elif is_known and name:
            border = (0, 220, 60)
            txt    = f"KNOWN: {name.upper()} — HR ACTIVE"
        elif boxes:
            border = (60, 60, 255)
            txt    = "UNKNOWN — HR PAUSED"
        else:
            border = (60, 60, 255)
            txt    = "SCANNING FOR FACE..."

        cv2.rectangle(img, (0,0), (w-1,h-1), border, 3)
        cv2.rectangle(img, (0,h-36), (w,h), (0,0,0), -1)
        cv2.putText(img, txt, (10, h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, border, 2)

    # Status indicators top-right
    pir_col  = (0,180,255) if pir_triggered else (60,60,80)
    pir_txt  = "PIR: ACTIVE" if pir_triggered else "PIR: idle"
    cv2.putText(img, pir_txt, (w-130, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, pir_col, 1)

    snd_col  = (0,140,255) if sound_triggered else (60,60,80)
    snd_txt  = "SND: ACTIVE" if sound_triggered else "SND: idle"
    cv2.putText(img, snd_txt, (w-130, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, snd_col, 1)

    ts = time.strftime("%H:%M:%S")
    cv2.putText(img, ts, (w-78, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes() if ok else b""


# ── Camera worker ─────────────────────────────────────────────────────────────
def _camera_worker(cv2, fr, known_enc, known_names):
    """
    Camera loop. Runs continuously but only does face recognition
    when PIR is triggered. When PIR is idle, emits a dark 'waiting' frame.
    """
    global _manual_detect

    cam = cap = None

    def _open_camera():
        nonlocal cam, cap
        if USE_PICAMERA2:
            try:
                from picamera2 import Picamera2
                cam = Picamera2()
                cam.configure(cam.create_video_configuration(
                    main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"}))
                cam.start()
                time.sleep(1.5)
                log.info("Pi Camera opened")
                return True
            except Exception as e:
                log.warning("Pi Camera failed (%s) — trying USB", e)
                cam = None
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            log.info("USB webcam opened")
            return True
        log.error("Could not open any camera!")
        return False

    def _close_camera():
        nonlocal cam, cap
        if cam:
            try: cam.stop(); cam.close()
            except: pass
            cam = None
        if cap:
            try: cap.release()
            except: pass
            cap = None
        log.info("Camera closed (PIR idle)")

    def _grab_frame():
        """Grab one frame. Returns (bgr, rgb) or (None, None)."""
        if cam:
            try:
                rgb = cam.capture_array()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                return bgr, rgb
            except: return None, None
        elif cap:
            ret, bgr = cap.read()
            if ret:
                return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return None, None

    interval         = 1.0 / STREAM_FPS
    last_detect_time = 0.0
    last_unknown_alert_time = 0.0
    last_sound_alert_time   = 0.0
    no_face_duration = 0.0
    sweep_idx        = 0
    SWEEP_ANGLES     = [0, -30, -60, -90, -60, -30, 0, 30, 60, 90, 60, 30]
    cached_boxes        = []
    cached_known        = False
    cached_name         = ""
    cached_hr_gate_open = False
    camera_open         = False
    
    sound_eval_pending     = False
    sound_eval_start_time  = 0.0
    eyes_closed_start_time = 0.0
    eyes_closed_history    = deque(maxlen=6)

    # Pre-build idle frame
    idle_bgr = __import__('numpy').full((FRAME_HEIGHT, FRAME_WIDTH, 3), 15,
                                         dtype=__import__('numpy').uint8)

    while True:
        t0 = time.time()

        # ── PIR & Sound gate: open/close camera ───────────────────────────────
        camera_should_open = (pir_triggered or sound_triggered or _manual_detect)
        
        if camera_should_open and not camera_open:
            log.info("PIR/Sound active (PIR=%s, Sound=%s) — opening camera", pir_triggered, sound_triggered)
            camera_open = _open_camera()
            cached_boxes = []
            cached_known = False
            cached_name  = ""
            cached_hr_gate_open = False
            time.sleep(0.3)   # brief settle
            
            # If sound woke it, start the evaluation window
            if sound_triggered:
                sound_eval_start_time = time.time()
                sound_eval_pending = True
                eyes_closed_start_time = 0.0
                _set_distress(False)

        elif not camera_should_open and camera_open:
            _close_camera()
            camera_open  = False
            cached_boxes = []
            cached_known = False
            cached_name  = ""
            cached_hr_gate_open = False
            sound_eval_pending = False
            _set_distress(False)
            _set_state(False, "")
            # Center servo
            if gpio_servo:
                try:
                    set_servo_angle(0)
                    time.sleep(0.5)
                except:
                    pass
            sweep_idx = 0
            no_face_duration = 0.0

        # Start evaluation if sound triggers while camera is already open
        if camera_open and sound_triggered and not sound_eval_pending:
            sound_eval_start_time = time.time()
            sound_eval_pending = True
            eyes_closed_start_time = 0.0
            _set_distress(False)
            log.info("🔊 Sound trigger (while camera open): Starting evaluation...")

        # ── Generate frame ────────────────────────────────────────────────────
        if camera_open:
            bgr, rgb = _grab_frame()
            if bgr is None:
                time.sleep(0.05)
                continue

            now = time.time()
            if (now - last_detect_time) >= DETECT_EVERY or _manual_detect:
                _manual_detect   = False
                last_detect_time = now
                cached_known, cached_name, cached_boxes, eyes_closed = _recognize(
                    fr, rgb, known_enc, known_names
                )
                
                # Verify face is in target detection zone or beside it
                face_in_zone = False
                for box in cached_boxes:
                    b_name, b_known, x, y, bw, bh, face_eyes_closed = box
                    if b_known:
                        face_center_x = x + bw / 2
                        face_center_y = y + bh / 2
                        
                        expanded_left   = config.ZONE_LEFT   - config.ZONE_MARGIN
                        expanded_right  = config.ZONE_RIGHT  + config.ZONE_MARGIN
                        expanded_top    = config.ZONE_TOP    - config.ZONE_MARGIN
                        expanded_bottom = config.ZONE_BOTTOM + config.ZONE_MARGIN
                        
                        if (expanded_left <= face_center_x <= expanded_right) and (expanded_top <= face_center_y <= expanded_bottom):
                            face_in_zone = True
                            break
                            
                hr_gate_open = cached_known and face_in_zone
                cached_hr_gate_open = hr_gate_open
                _set_state(hr_gate_open, cached_name)

                # Check for unknown face detection
                if not cached_known and cached_name == "Unknown":
                    if (now - last_unknown_alert_time) > config.UNKNOWN_FACE_COOLDOWN:
                        last_unknown_alert_time = now
                        import tempfile
                        tmp_img = os.path.join(tempfile.gettempdir(), f"unknown_face_{int(now)}.jpg")
                        try:
                            cv2.imwrite(tmp_img, bgr)
                            def send_async():
                                msg = "🚨 <b>WARNING:</b> Unknown person detected at the gate!"
                                config.send_alert(msg, tmp_img)
                                try:
                                    os.remove(tmp_img)
                                except:
                                    pass
                            threading.Thread(target=send_async, daemon=True).start()
                        except Exception as e:
                            log.error("Failed to process unknown face alert: %s", e)

                # Append to sliding window
                if cached_known:
                    eyes_closed_history.append(eyes_closed)
                else:
                    eyes_closed_history.append(False)

                # ── Universal Eye Distress Detection (Always active when camera open and known face present) ──
                if cached_known and eyes_closed:
                    if eyes_closed_start_time == 0.0:
                        eyes_closed_start_time = now
                        log.info("👁️ Eye closure detected for %s. Starting timer...", cached_name)

                # Verify sliding window state: if ratio of closed eyes is too low, reset the timer
                if len(eyes_closed_history) > 0:
                    closed_count = sum(1 for state in eyes_closed_history if state)
                    ratio = closed_count / len(eyes_closed_history)
                    if ratio < 0.5:
                        eyes_closed_start_time = 0.0
                else:
                    eyes_closed_start_time = 0.0

                if eyes_closed_start_time != 0.0 and (now - eyes_closed_start_time) >= config.EYES_CLOSED_DURATION:
                    if not distress_active:
                        sound_eval_pending = False  # Clear pending sound scan if distress is triggered
                        _set_distress(True)
                        _set_state(cached_hr_gate_open, cached_name)
                        log.warning("🚨 DISTRESS SIGNAL DETECTED: %s eyes closed for %.1fs!", cached_name, now - eyes_closed_start_time)

                        import tempfile
                        tmp_img = os.path.join(tempfile.gettempdir(), f"distress_{int(now)}.jpg")
                        try:
                            cv2.imwrite(tmp_img, bgr)
                            _b_name = cached_name  # capture for closure
                            def send_async(_tmp=tmp_img, _name=_b_name):
                                msg = f"🚨 <b>EMERGENCY DISTRESS ALERT:</b> {_name} detected in distress (Closed Eyes) at the gate!"
                                config.send_alert(msg, _tmp)
                                try: os.remove(_tmp)
                                except: pass
                            threading.Thread(target=send_async, daemon=True).start()

                            # Auto-reset distress indicator after 5 seconds
                            def reset_distress():
                                time.sleep(5.0)
                                _set_distress(False)
                            threading.Thread(target=reset_distress, daemon=True).start()
                        except Exception as e:
                            log.error("Failed to process distress alert: %s", e)

                # ── Sound Scan Evaluation Decision Tree ──
                if sound_eval_pending:
                    # Timeout: No face found in 10 seconds
                    if now - sound_eval_start_time > 10.0:
                        sound_eval_pending = False
                        log.info("🔊 Sound evaluation timeout reached (10s) — no face found")
                        if config.ENABLE_SOUND_ALERT and (now - last_sound_alert_time) > config.SOUND_COOLDOWN:
                            last_sound_alert_time = now
                            import tempfile
                            tmp_img = os.path.join(tempfile.gettempdir(), f"sound_alert_{int(now)}.jpg")
                            try:
                                cv2.imwrite(tmp_img, bgr)
                                def send_async():
                                    msg = "🔊 <b>NOTICE:</b> Loud noise detected at the gate, but no face was found."
                                    config.send_alert(msg, tmp_img)
                                    try: os.remove(tmp_img)
                                    except: pass
                                threading.Thread(target=send_async, daemon=True).start()
                            except Exception as e:
                                log.error("Failed to process sound alert: %s", e)

                    elif cached_boxes:
                        known_box = None
                        unknown_box = None
                        for box in cached_boxes:
                            if box[1]: # is_known
                                known_box = box
                                break
                            else:
                                unknown_box = box

                        if known_box:
                            # Known face found
                            b_name, b_known, x, y, bw, bh, face_eyes_closed = known_box
                            if not face_eyes_closed:
                                # Eyes open / normal face
                                sound_eval_pending = False
                                log.info("👁️ %s looks normal (eyes open). Sending sound notice.", b_name)
                                if config.ENABLE_SOUND_ALERT and (now - last_sound_alert_time) > config.SOUND_COOLDOWN:
                                    last_sound_alert_time = now
                                    import tempfile
                                    tmp_img = os.path.join(tempfile.gettempdir(), f"sound_notice_{int(now)}.jpg")
                                    try:
                                        cv2.imwrite(tmp_img, bgr)
                                        def send_async():
                                            msg = f"🔊 <b>NOTICE:</b> Loud noise detected at the gate. {b_name} is present and looks OK."
                                            config.send_alert(msg, tmp_img)
                                            try: os.remove(tmp_img)
                                            except: pass
                                        threading.Thread(target=send_async, daemon=True).start()
                                    except Exception as e:
                                        log.error("Failed to send sound notice: %s", e)

                        elif unknown_box:
                            sound_eval_pending = False
                            log.info("👤 Unknown face detected during sound scan evaluation.")

            # ── Servo sweep logic ──
            if not cached_boxes:
                no_face_duration += interval
                if no_face_duration >= 3.0:
                    no_face_duration = 0.0
                    if gpio_servo:
                        sweep_idx = (sweep_idx + 1) % len(SWEEP_ANGLES)
                        target_angle = SWEEP_ANGLES[sweep_idx]
                        log.info("Scanning: No face detected. Panning servo to %d°", target_angle)
                        try:
                            set_servo_angle(target_angle)
                            time.sleep(0.5)
                            if cap:
                                for _ in range(3):
                                    cap.read()
                        except Exception as e:
                            log.warning("Servo write error: %s", e)
                    else:
                        log.info("Scanning: No face detected (Servo simulation: panning)")
            else:
                no_face_duration = 0.0

            jpeg = _annotate(cv2, bgr, cached_boxes, cached_known, cached_name,
                             camera_active=True, distress=distress_active, face_in_zone=cached_hr_gate_open)
        else:
            jpeg = _annotate(cv2, idle_bgr, [], False, "",
                             camera_active=False)

        _set_frame(jpeg)

        elapsed = time.time() - t0
        sleep_t = interval - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)


# ── PIR thread ────────────────────────────────────────────────────────────────
def _pir_thread():
    """
    Monitors HC-SR501 using gpiozero.
    Motion detected → pir_triggered = True → camera wakes
    No motion for PERSON_TIMEOUT sec → pir_triggered = False
    """
    global pir_triggered

    if config.BYPASS_PIR:
        pir_triggered = True
        log.info("⚠️  PIR BYPASSED — camera is always ON (BYPASS_PIR=True in config.py)")
        while True:
            pir_triggered = True
            time.sleep(5)

    if gpio_sensor is None:
        log.warning("PIR sensor unavailable. Defaulting to camera always-on mode.")
        pir_triggered = True
        return

    last_pir_time = time.time() if (gpio_sensor and gpio_sensor.value) else 0.0

    def _on_motion():
        nonlocal last_pir_time
        last_pir_time = time.time()
        with _gate_lock:
            global pir_triggered
            pir_triggered = True
        log.info("🟡 PIR motion detected — camera waking up")

    gpio_sensor.when_activated = _on_motion

    try:
        while True:
            if gpio_sensor and gpio_sensor.value:
                last_pir_time = time.time()
                if not pir_triggered:
                    with _gate_lock:
                        pir_triggered = True
                    log.info("🟡 PIR motion detected (polling) — camera waking up")
            if pir_triggered and (time.time() - last_pir_time) > PERSON_TIMEOUT:
                log.info("PIR idle %ds — setting PIR inactive", PERSON_TIMEOUT)
                with _gate_lock:
                    pir_triggered = False
            time.sleep(1)
    except Exception as e:
        log.error("PIR monitoring thread error: %s", e)


# ── Sound Sensor thread ──────────────────────────────────────────────────────
def _sound_thread():
    """
    Monitors KY-037 sound sensor digital output.
    When a loud noise is detected:
      1. sound_triggered = True
      2. Wakes up the camera
      3. Initiates a 15-second scan window to evaluate faces
    """
    global sound_triggered
    if gpio_sound is None:
        log.warning("Sound sensor unavailable. Sound alerts disabled.")
        return

    last_trigger_time = 0.0

    def _on_sound_detected():
        nonlocal last_trigger_time
        now = time.time()
        if now - last_trigger_time < 2.0:
            return
        last_trigger_time = now

        global sound_triggered
        with _gate_lock:
            sound_triggered = True
        log.info("🔊 Loud sound detected on GPIO %d!", config.SOUND_PIN)

    # In LM393 boards, DO goes LOW when sound is heard.
    gpio_sound.when_activated = _on_sound_detected

    try:
        while True:
            if sound_triggered:
                if time.time() - last_trigger_time > 15.0:
                    with _gate_lock:
                        sound_triggered = False
                    log.info("🔊 Sound trigger timed out after 15s — resetting")
            time.sleep(1)
    except Exception as e:
        log.error("Sound monitoring thread error: %s", e)


# ── MJPEG stream generator ────────────────────────────────────────────────────
def generate_frames():
    """Yields MJPEG boundary frames for Flask /video_feed."""
    BOUNDARY = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    TAIL     = b"\r\n"
    while True:
        with _frame_lock:
            frame = current_frame
        if frame:
            yield BOUNDARY + frame + TAIL
        time.sleep(1.0 / STREAM_FPS)


# ── Public API ─────────────────────────────────────────────────────────────────
def start_gate():
    """Called once by dashboard.py at startup."""
    try:
        import face_recognition as fr
        import cv2
    except ImportError:
        log.error("face_recognition not installed!")
        log.error("  pip install face_recognition opencv-python-headless")
        global person_detected
        person_detected = True   # fail-open
        return

    known_enc, known_names = _load_known_faces()

    t_cam = threading.Thread(
        target=_camera_worker,
        args=(cv2, fr, known_enc, known_names),
        daemon=True
    )
    t_cam.start()

    t_pir = threading.Thread(target=_pir_thread, daemon=True)
    t_pir.start()

    t_snd = threading.Thread(target=_sound_thread, daemon=True)
    t_snd.start()

    log.info("Gate started — camera wakes on PIR (GPIO %d) or Sound (GPIO %d)", PIR_PIN, config.SOUND_PIN)
    if known_names:
        log.info("Enrolled users: %s", ", ".join(known_names))
    else:
        log.warning("No enrolled faces — enrol via: python3 enrol_face_web.py")


# ── Standalone test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", action="store_true", help="Run stream (simulate PIR active)")
    parser.add_argument("--usb",    action="store_true", help="Use USB webcam")
    args = parser.parse_args()

    if args.usb:
        USE_PICAMERA2 = False

    try:
        import face_recognition as fr
        import cv2
    except ImportError:
        print("ERROR: pip install face_recognition opencv-python-headless")
        raise SystemExit(1)

    known_enc, known_names = _load_known_faces()
    print(f"\nEnrolled: {known_names or 'NONE — run enrol_face_web.py first!'}")

    if args.stream:
        # Simulate PIR trigger so camera activates
        print("\nSimulating PIR trigger — camera will activate")
        print("Press Ctrl+C to stop\n")
        pir_triggered = True
        start_gate()
        try:
            while True:
                print(f"  PIR={pir_triggered}  known={person_detected}  "
                      f"name='{recognized_name}'  "
                      f"frame={'ready' if current_frame else 'none'}", end="\r")
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        parser.print_help()
