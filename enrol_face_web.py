#!/usr/bin/env python3
"""
enrol_face_web.py
─────────────────
Web interface for face enrollment.
Run on Pi, open browser to http://<pi-ip>:5001

Usage:
    python3 enrol_face_web.py
    python3 enrol_face_web.py --usb    # USB webcam instead of Pi Camera
"""

import os, time, threading, base64, numpy as np
from flask import Flask, Response, render_template_string, request, jsonify

KNOWN_FACES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_faces")
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
USE_PICAMERA2 = True

app = Flask(__name__)

# Shared state
_current_frame = None
_frame_lock    = threading.Lock()
_status        = {"face_visible": False, "count": 0, "total": 0, "msg": "Waiting…", "done": False}
_capture_cmd   = {"active": False, "name": ""}

# ── Camera thread ──────────────────────────────────────────────────────────────
def camera_thread():
    global _current_frame, _status, _capture_cmd
    try:
        import face_recognition, cv2
    except ImportError:
        _status["msg"] = "ERROR: pip install face_recognition opencv-python-headless"
        return

    # Open camera
    cam, cap = None, None
    if USE_PICAMERA2:
        try:
            from picamera2 import Picamera2
            cam = Picamera2()
            cam.configure(cam.create_video_configuration(
                main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"}))
            cam.start(); time.sleep(1.5)
        except Exception:
            cam = None
    if cam is None:
        import cv2
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    import cv2
    embeddings = []
    last_det = 0

    while True:
        t0 = time.time()
        if cam:
            rgb = cam.capture_array()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            ret, bgr = cap.read()
            if not ret:
                time.sleep(0.05); continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        now = time.time()
        face_visible = False
        locs = []
        if now - last_det >= 0.4:
            last_det = now
            locs = face_recognition.face_locations(rgb, model="hog")
            face_visible = len(locs) == 1
            _status["face_visible"] = face_visible

        # If capturing, collect embeddings
        if _capture_cmd["active"] and face_visible:
            enc = face_recognition.face_encodings(rgb, locs)
            if enc:
                embeddings.append(enc[0])
                _status["count"] = len(embeddings)
                _status["msg"]   = f"Capturing… {len(embeddings)}/15"
                if len(embeddings) >= 15:
                    # Save
                    name = _capture_cmd["name"]
                    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
                    np.save(os.path.join(KNOWN_FACES_DIR, f"{name}.npy"),
                            np.mean(embeddings, axis=0))
                    _status["msg"]  = f"✅ {name} enrolled successfully!"
                    _status["done"] = True
                    _capture_cmd["active"] = False
                    embeddings = []

        # Annotate frame
        img = bgr.copy()
        h, w = img.shape[:2]
        for (top, right, bottom, left) in locs:
            color = (0, 220, 60) if len(locs) == 1 else (60, 60, 255)
            cv2.rectangle(img, (left, top), (right, bottom), color, 2)

        # Status bar
        if _capture_cmd["active"]:
            pct = int((len(embeddings) / 15) * (w - 20))
            cv2.rectangle(img, (10, h-30), (10+pct, h-10), (0,220,60), -1)
            cv2.rectangle(img, (10, h-30), (w-10, h-10), (100,100,100), 1)
            cv2.putText(img, f"Capturing {len(embeddings)}/15", (14, h-14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        else:
            if face_visible:
                cv2.putText(img, "Face detected — ready to capture",
                            (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,220,60), 2)
                cv2.rectangle(img, (0,0), (w-1,h-1), (0,220,60), 3)
            else:
                cv2.putText(img, "No face — look at camera",
                            (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60,60,255), 2)
                cv2.rectangle(img, (0,0), (w-1,h-1), (60,60,255), 3)

        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with _frame_lock:
                _current_frame = buf.tobytes()

        elapsed = time.time() - t0
        time.sleep(max(0, 0.1 - elapsed))

def gen_frames():
    while True:
        with _frame_lock:
            f = _current_frame
        if f:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
        time.sleep(0.1)

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/video")
def video():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/capture", methods=["POST"])
def api_capture():
    name = request.json.get("name", "").strip()
    if not name:
        return jsonify({"ok": False, "msg": "Enter a name first"})
    if not _status["face_visible"]:
        return jsonify({"ok": False, "msg": "No face visible — look at the camera"})
    _status.update({"count": 0, "total": 15, "msg": "Starting…", "done": False})
    _capture_cmd["active"] = True
    _capture_cmd["name"]   = name
    return jsonify({"ok": True, "msg": f"Capturing {name}…"})

@app.route("/api/status")
def api_status():
    enrolled = []
    if os.path.isdir(KNOWN_FACES_DIR):
        enrolled = [f[:-4] for f in sorted(os.listdir(KNOWN_FACES_DIR)) if f.endswith(".npy")]
    return jsonify({**_status, "enrolled": enrolled})

@app.route("/api/delete", methods=["POST"])
def api_delete():
    name = request.json.get("name", "").strip()
    path = os.path.join(KNOWN_FACES_DIR, f"{name}.npy")
    if os.path.exists(path):
        os.remove(path)
        return jsonify({"ok": True})
    return jsonify({"ok": False, "msg": "Not found"})

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CSI Pulse — Face Enrollment</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--bg:#060b14;--card:#0d1829;--accent:#00d4ff;--green:#2ed573;--red:#ff4757;--amber:#ffa502;--muted:#4a7fa5;--text:#e8f4ff}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:24px}
body::before{content:'';position:fixed;inset:0;background-image:linear-gradient(rgba(0,212,255,.02) 1px,transparent 1px),linear-gradient(90deg,rgba(0,212,255,.02) 1px,transparent 1px);background-size:44px 44px;pointer-events:none}
.wrap{position:relative;z-index:1;width:100%;max-width:760px}
h1{font-family:'Orbitron',monospace;font-size:1.1rem;letter-spacing:3px;color:var(--accent);text-align:center;margin-bottom:4px}
.sub{text-align:center;color:var(--muted);font-size:.8rem;letter-spacing:1px;margin-bottom:24px}
.card{background:var(--card);border:1px solid rgba(0,212,255,.1);border-radius:20px;padding:20px;margin-bottom:16px}

/* camera */
.cam-wrap{position:relative;border-radius:12px;overflow:hidden;background:#000;border:3px solid rgba(0,212,255,.1);transition:border-color .3s}
.cam-wrap img{width:100%;display:block}
.cam-wrap.ok{border-color:rgba(46,213,115,.6);box-shadow:0 0 20px rgba(46,213,115,.2)}
.cam-wrap.bad{border-color:rgba(255,71,87,.5);box-shadow:0 0 14px rgba(255,71,87,.15)}
.face-pill{position:absolute;top:12px;left:12px;padding:5px 14px;border-radius:999px;font-size:.78rem;font-weight:600;backdrop-filter:blur(6px)}
.face-pill.ok{background:rgba(0,60,20,.8);color:var(--green);border:1px solid rgba(46,213,115,.4)}
.face-pill.bad{background:rgba(60,0,0,.8);color:var(--red);border:1px solid rgba(255,71,87,.3)}

/* progress */
.prog-wrap{margin-top:14px;display:none}
.prog-track{height:8px;background:rgba(255,255,255,.06);border-radius:999px;overflow:hidden;margin-bottom:6px}
.prog-fill{height:100%;background:linear-gradient(90deg,var(--accent),#7c5cbf);border-radius:999px;width:0%;transition:width .3s}
.prog-msg{font-size:.8rem;color:var(--muted);text-align:center}

/* input + button */
.row{display:flex;gap:12px;margin-top:16px}
input[type=text]{flex:1;background:rgba(255,255,255,.04);border:1px solid rgba(0,212,255,.15);border-radius:10px;padding:12px 16px;color:var(--text);font-size:.95rem;outline:none;transition:border .2s}
input[type=text]:focus{border-color:rgba(0,212,255,.5)}
.btn{padding:12px 24px;border:none;border-radius:10px;font-family:'Orbitron',monospace;font-size:.8rem;font-weight:700;letter-spacing:1.5px;cursor:pointer;transition:all .2s;white-space:nowrap}
.btn-cap{background:linear-gradient(135deg,#00d4ff,#0099cc);color:#060b14}
.btn-cap:hover{transform:translateY(-2px);box-shadow:0 6px 20px rgba(0,212,255,.4)}
.btn-cap:disabled{background:#1a2a3a;color:#4a7fa5;cursor:not-allowed;transform:none;box-shadow:none}

/* toast */
#toast{position:fixed;bottom:28px;left:50%;transform:translateX(-50%);padding:12px 24px;border-radius:999px;font-size:.85rem;font-weight:500;backdrop-filter:blur(10px);opacity:0;transition:opacity .3s;pointer-events:none;z-index:999}
#toast.show{opacity:1}
#toast.ok{background:rgba(46,213,115,.2);border:1px solid rgba(46,213,115,.4);color:var(--green)}
#toast.err{background:rgba(255,71,87,.2);border:1px solid rgba(255,71,87,.3);color:var(--red)}

/* enrolled list */
.enrolled-title{font-size:.7rem;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin-bottom:12px}
.user-row{display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(46,213,115,.05);border:1px solid rgba(46,213,115,.15);border-radius:10px;margin-bottom:8px}
.user-name{font-weight:600;color:var(--green)}
.del-btn{background:rgba(255,71,87,.15);border:1px solid rgba(255,71,87,.3);color:var(--red);padding:4px 12px;border-radius:6px;font-size:.75rem;cursor:pointer;transition:all .2s}
.del-btn:hover{background:rgba(255,71,87,.3)}
.no-users{color:var(--muted);font-size:.85rem;text-align:center;padding:12px}
</style>
</head>
<body>
<div class="wrap">
  <h1>FACE ENROLLMENT</h1>
  <p class="sub">CSI Pulse · Identity Registration</p>

  <div class="card">
    <div class="cam-wrap bad" id="cam-wrap">
      <img src="/video" alt="Camera">
      <div class="face-pill bad" id="face-pill">⚫ No Face</div>
    </div>
    <div class="prog-wrap" id="prog-wrap">
      <div class="prog-track"><div class="prog-fill" id="prog-fill"></div></div>
      <div class="prog-msg" id="prog-msg">Capturing…</div>
    </div>
    <div class="row">
      <input type="text" id="name-input" placeholder='Enter name (e.g. "Ahmed")' maxlength="32">
      <button class="btn btn-cap" id="cap-btn" onclick="startCapture()">📸 ENROL FACE</button>
    </div>
  </div>

  <div class="card">
    <div class="enrolled-title">👥 Enrolled Users</div>
    <div id="enrolled-list"><div class="no-users">No users enrolled yet</div></div>
  </div>
</div>

<div id="toast"></div>

<script>
let capturing = false;

function toast(msg, type='ok') {
  const t = document.getElementById('toast');
  t.textContent = msg; t.className = 'show ' + type;
  setTimeout(() => t.className = '', 3000);
}

async function startCapture() {
  const name = document.getElementById('name-input').value.trim();
  if (!name) { toast('Enter a name first', 'err'); return; }
  const r = await fetch('/api/capture', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({name})
  });
  const d = await r.json();
  if (!d.ok) { toast(d.msg, 'err'); return; }
  capturing = true;
  document.getElementById('cap-btn').disabled = true;
  document.getElementById('prog-wrap').style.display = 'block';
  toast('Capturing — hold still!', 'ok');
}

async function poll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();

    // Face pill
    const camWrap  = document.getElementById('cam-wrap');
    const facePill = document.getElementById('face-pill');
    if (d.face_visible) {
      camWrap.className  = 'cam-wrap ok';
      facePill.className = 'face-pill ok';
      facePill.textContent = '🟢 Face Detected — Ready';
    } else {
      camWrap.className  = 'cam-wrap bad';
      facePill.className = 'face-pill bad';
      facePill.textContent = '🔴 No Face — Look at Camera';
    }

    // Progress
    if (capturing) {
      const pct = Math.min(100, (d.count / 15) * 100);
      document.getElementById('prog-fill').style.width = pct + '%';
      document.getElementById('prog-msg').textContent  = d.msg;
      if (d.done) {
        capturing = false;
        document.getElementById('cap-btn').disabled = false;
        document.getElementById('prog-wrap').style.display = 'none';
        document.getElementById('prog-fill').style.width = '0%';
        document.getElementById('name-input').value = '';
        toast(d.msg, 'ok');
      }
    }

    // Enrolled list
    const list = document.getElementById('enrolled-list');
    if (d.enrolled && d.enrolled.length > 0) {
      list.innerHTML = d.enrolled.map(name => `
        <div class="user-row">
          <span class="user-name">✅ ${name}</span>
          <button class="del-btn" onclick="deleteUser('${name}')">🗑 Remove</button>
        </div>`).join('');
    } else {
      list.innerHTML = '<div class="no-users">No users enrolled yet</div>';
    }
  } catch(e) {}
}

async function deleteUser(name) {
  if (!confirm(`Remove "${name}" from the system?`)) return;
  await fetch('/api/delete', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({name})
  });
  toast(`${name} removed`, 'err');
}

poll();
setInterval(poll, 600);
</script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--usb", action="store_true", help="Use USB webcam")
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()
    if args.usb:
        USE_PICAMERA2 = False

    t = threading.Thread(target=camera_thread, daemon=True)
    t.start()
    print(f"\n📷  Enrollment UI running!")
    print(f"   Open browser → http://<pi-ip>:{args.port}\n")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
