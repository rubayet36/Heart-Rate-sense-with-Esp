#!/usr/bin/env python3
"""
CSI Heart Rate Monitor — Web Dashboard
Usage: python3 dashboard.py -p /dev/ttyACM0
Then open browser to: http://<raspberry-pi-ip>:5000
"""

import threading
import serial
import csv
import json
import ast
import argparse
import numpy as np
from io import StringIO
from scipy.signal import butter, filtfilt, savgol_filter
import onnxruntime as ort
from collections import deque
from flask import Flask, jsonify, render_template_string
import os
import time
import config

# ── PIR + Camera person-detection gate ────────────────────────────────────────
try:
    import camera_person_gate as _gate
    GATE_AVAILABLE = True
except ImportError:
    GATE_AVAILABLE = False
    class _gate:                          # stub so the rest of the code compiles
        person_detected = True            # default: always on if no gate module
        pir_triggered   = False
        sound_triggered = False
        distress_active = False
        def start_gate(): pass

app = Flask(__name__)

# ── Global state ───────────────────────────────────────────────────────────────
current_bpm  = 0.0   # FFT-based (primary, accurate on real hardware)
cnn_bpm      = 0.0   # CNN model output (reference only)
bpm_history  = deque(maxlen=120)
status_msg   = "Starting up…"
is_connected = False
sample_count = 0
MIN_BPM      = None
MAX_BPM      = None
occupancy    = 0
movement     = 0
hr_active    = False   # True when a person is confirmed by camera gate

DATA_COLS = ["type","id","mac","rssi","rate","sig_mode","mcs","bandwidth",
             "smoothing","not_sounding","aggregation","stbc","fec_coding",
             "sgi","noise_floor","ampdu_cnt","channel","secondary_channel",
             "local_timestamp","ant","sig_len","rx_state","len","first_word","data"]
DATA_COLS_C56 = ["type","id","mac","rssi","rate","noise_floor","fft_gain",
                 "agc_gain","channel","local_timestamp","sig_len","rx_state",
                 "len","first_word","data"]

# ── Signal processing ──────────────────────────────────────────────────────────
def parse_amplitudes(csi_str):
    vals = ast.literal_eval(csi_str)
    pairs = np.array(vals).reshape(-1, 2)
    return np.abs(pairs[:, 1] + 1j * pairs[:, 0])

def bandpass(sig, lo, hi, fs, order=3):
    nyq = fs / 2
    b, a = butter(order, [lo / nyq, hi / nyq], btype='band')
    return filtfilt(b, a, np.asarray(sig, float))

def sg_smooth(sig, wl=15, po=3):
    x = np.asarray(sig, float)
    if x.size == 0:
        return x
    if wl >= x.size:
        wl = x.size - 1 if x.size % 2 == 0 else x.size - 2
    if wl % 2 == 0:
        wl -= 1
    if wl < po + 2:
        return x
    return savgol_filter(x, wl, po)

def fft_bpm_estimate(amp_buf, fs=20.0):
    """
    Physics-based HR estimate from CSI amplitude variance.
    Works on real hardware regardless of training domain.
    amp_buf: np.ndarray shape (T, N_subcarriers)
    """
    signal = amp_buf.mean(axis=1).astype(np.float64)
    signal -= signal.mean()   # remove DC
    nyq = fs / 2.0
    try:
        b, a = butter(3, [0.8 / nyq, 3.33 / nyq], btype='band')
        signal = filtfilt(b, a, signal)
    except Exception:
        pass
    signal *= np.hanning(len(signal))
    n     = len(signal)
    n_fft = max(2 ** int(np.ceil(np.log2(n))) * 4, 512)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(np.fft.rfft(signal, n=n_fft)) ** 2
    mask  = (freqs >= 0.8) & (freqs <= 3.33)
    if not mask.any():
        return 0.0
    return float(freqs[mask][np.argmax(power[mask])] * 60.0)

# ── Background reader thread ───────────────────────────────────────────────────
def csi_reader(port, ort_session, hr_out_idx):
    global current_bpm, cnn_bpm, status_msg, is_connected, sample_count, MIN_BPM, MAX_BPM, occupancy, movement, hr_active
    feat_buf = []   # stores (30,) vectors: [15 amp + 15 phase]
    amp_buf  = []   # stores raw amps for FFT fallback (192 each)
    WINDOW   = 400  # must match training
    N_SC     = 15   # subcarriers to select for model
    ort_inp  = ort_session.get_inputs()[0].name
    try:
        ser = serial.Serial(port=port, baudrate=921600,
                            bytesize=8, parity='N', stopbits=1, timeout=3)
        is_connected = True
        status_msg   = "Connected — warming up…"
    except Exception as e:
        status_msg = f"Serial error: {e}"
        return

    while True:
        try:
            raw = str(ser.readline())
            raw = raw.lstrip("b'").rstrip("\\r\\n'")
            if 'CSI_DATA' not in raw:
                continue
            row = next(csv.reader(StringIO(raw)))
            if len(row) not in (len(DATA_COLS), len(DATA_COLS_C56)):
                continue
            try:
                csi_len = int(row[-3])
            except ValueError:
                continue
            try:
                csi_raw = json.loads(row[-1])
            except json.JSONDecodeError:
                continue
            if csi_len != len(csi_raw):
                continue

            amps   = parse_amplitudes(row[24])  # full amplitude vector (192)

            # --- Build 30-feature vector for pretrained CNN ---
            phases = np.angle(
                (lambda v: (np.array(v).reshape(-1,2)[:,1] +
                            1j * np.array(v).reshape(-1,2)[:,0]))
                (ast.literal_eval(row[24]))
            )
            total  = len(amps)
            idx    = np.linspace(0, total - 1, N_SC, dtype=int)
            feat   = np.concatenate([amps[idx], phases[idx]]).astype(np.float32)  # (30,)

            feat_buf.append(feat)
            amp_buf.append(amps[:192] if len(amps) >= 192 else
                           np.pad(amps, (0, 192 - len(amps))).astype(np.float32))
            feat_buf = feat_buf[-WINDOW:]
            amp_buf  = amp_buf[-WINDOW:]
            sample_count = len(feat_buf)

            if len(feat_buf) < WINDOW:
                status_msg = f"Warming up — {len(feat_buf)}/{WINDOW} packets"
            elif not _gate.person_detected:
                # ── Gate check: no person confirmed → pause HR output ──────────
                hr_active   = False
                current_bpm = 0.0
                status_msg  = "No person detected — HR paused"
            else:
                # Pretrained CNN inference
                ml_win   = np.stack(feat_buf, axis=0)       # (400, 30)
                w_mean   = ml_win.mean()
                w_std    = ml_win.std() + 1e-8
                ml_win   = (ml_win - w_mean) / w_std
                inp      = ml_win[np.newaxis, ...].astype(np.float32)  # (1, 400, 30)
                results  = ort_session.run(None, {ort_inp: inp})
                _cnn_bpm = float(results[hr_out_idx][0][0])
                _cnn_bpm = max(40.0, min(200.0, _cnn_bpm))
                cnn_bpm  = round(_cnn_bpm, 1)

                # ── PRIMARY: FFT-based BPM (accurate on real hardware) ──
                amp_matrix   = np.stack(amp_buf, axis=0)   # (400, 192)
                _fft_bpm     = fft_bpm_estimate(amp_matrix)
                _fft_bpm     = max(40.0, min(200.0, _fft_bpm))
                # EMA smoothing on FFT output
                if not hasattr(csi_reader, '_fft_ema'):
                    csi_reader._fft_ema = _fft_bpm
                csi_reader._fft_ema = 0.15 * _fft_bpm + 0.85 * csi_reader._fft_ema
                fft_bpm_smooth = round(csi_reader._fft_ema, 1)

                current_bpm = fft_bpm_smooth   # FFT is primary
                
                # Check for high heart rate alert (BPM >= 100)
                if current_bpm >= config.HR_THRESHOLD and hr_active:
                    now = time.time()
                    if not hasattr(csi_reader, '_last_hr_alert_time'):
                        csi_reader._last_hr_alert_time = 0.0
                    if (now - csi_reader._last_hr_alert_time) > config.HIGH_HR_COOLDOWN:
                        csi_reader._last_hr_alert_time = now
                        rec_name = getattr(_gate, 'recognized_name', 'User') or 'User'
                        def send_hr_alert():
                            msg = f"⚠️ <b>HEALTH ALERT:</b> {rec_name}'s heart rate is critically high: <b>{current_bpm} BPM</b>!"
                            config.send_alert(msg)
                        threading.Thread(target=send_hr_alert, daemon=True).start()

                bpm_history.append(current_bpm)
                if MIN_BPM is None or current_bpm < MIN_BPM:
                    MIN_BPM = current_bpm
                if MAX_BPM is None or current_bpm > MAX_BPM:
                    MAX_BPM = current_bpm

                # Debug print
                raw_occ = float(results[0][0][0])
                raw_mov = float(results[1][0][0])
                if not hasattr(csi_reader, '_dbg_count'):
                    csi_reader._dbg_count = 0
                csi_reader._dbg_count += 1
                if csi_reader._dbg_count % 20 == 0:
                    print(f"[DEBUG] FFT={fft_bpm_smooth}  CNN={cnn_bpm}  occ_raw={raw_occ:.3f}  mov_raw={raw_mov:.3f}")

                # ── Hybrid presence detection ──────────────────────────────
                # The synthetic-trained model often outputs low occ values on
                # real hardware. We combine:
                #   1. Model output (lowered threshold to 0.25)
                #   2. Signal energy / variance — a body disrupts WiFi and
                #      raises amplitude variance above the empty-room baseline.
                amp_matrix  = np.stack(amp_buf, axis=0)          # (400, 192)
                amp_mean_ts = amp_matrix.mean(axis=1)            # mean per packet
                energy_var  = float(np.var(amp_mean_ts))         # overall variance

                # Calibrate thresholds from first 5 seconds of data
                if not hasattr(csi_reader, '_baseline_vars'):
                    csi_reader._baseline_vars = []
                    csi_reader._energy_thresh  = None
                if csi_reader._energy_thresh is None:
                    csi_reader._baseline_vars.append(energy_var)
                    if len(csi_reader._baseline_vars) >= 5:
                        # Set threshold = 3× the empty-room baseline variance
                        baseline = float(np.mean(csi_reader._baseline_vars))
                        csi_reader._energy_thresh = max(baseline * 3.0, 0.1)
                        print(f"[INFO] Presence baseline set: var={baseline:.4f}  threshold={csi_reader._energy_thresh:.4f}")
                    # Not calibrated yet — use model output only
                    occupancy = 1 if raw_occ > 0.25 else 0
                    movement  = 1 if raw_mov > 0.25 else 0
                else:
                    # Calibrated — use energy OR model (either can trigger)
                    energy_present = energy_var > csi_reader._energy_thresh
                    model_present  = raw_occ > 0.25
                    occupancy = 1 if (energy_present or model_present) else 0
                    movement  = 1 if raw_mov > 0.25 else 0

                hr_active  = True
                status_msg = "Live"

        except Exception:
            continue

# ── API ────────────────────────────────────────────────────────────────────────
@app.route('/api/status')
def api_status():
    hist = list(bpm_history)
    avg  = round(sum(hist) / len(hist), 1) if hist else 0
    # recognized_name is a new field added by the face-recognition gate
    rec_name = getattr(_gate, 'recognized_name', '')
    
    # Expose raw PIR pin state
    pir_raw = False
    if GATE_AVAILABLE and getattr(_gate, 'gpio_sensor', None) is not None:
        try:
            pir_raw = bool(_gate.gpio_sensor.value)
        except Exception:
            pass
            
    return jsonify({
        'bpm':              current_bpm,
        'cnn_bpm':          cnn_bpm,
        'history':          hist,
        'status':           status_msg,
        'connected':        is_connected,
        'samples':          sample_count,
        'min_bpm':          MIN_BPM or 0,
        'max_bpm':          MAX_BPM or 0,
        'avg_bpm':          avg,
        'occupancy':        occupancy,
        'movement':         movement,
        'hr_active':        hr_active,
        'pir_triggered':    _gate.pir_triggered,
        'pir_raw':          pir_raw,
        'person_detected':  _gate.person_detected,
        'recognized_name':  rec_name,
        'sound_triggered':  getattr(_gate, 'sound_triggered', False),
        'distress_active':  getattr(_gate, 'distress_active', False),
        'zone_left':        config.ZONE_LEFT,
        'zone_top':         config.ZONE_TOP,
        'zone_right':       config.ZONE_RIGHT,
        'zone_bottom':      config.ZONE_BOTTOM,
    })

@app.route('/video_feed')
def video_feed():
    """MJPEG stream from the Pi Camera with detection overlay."""
    from flask import Response
    if not GATE_AVAILABLE:
        return Response('Camera not available', status=503)
    return Response(
        _gate.generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/api/detect', methods=['POST'])
def api_detect():
    """Manually trigger a fresh person-detection check."""
    if GATE_AVAILABLE:
        _gate.trigger_detect()
        return jsonify({'ok': True, 'message': 'Detection triggered'})
    return jsonify({'ok': False, 'message': 'Gate not available'})

@app.route('/api/save_zone', methods=['POST'])
def api_save_zone():
    from flask import request
    data = request.json
    try:
        left = int(data.get('left', 220))
        top = int(data.get('top', 140))
        right = int(data.get('right', 420))
        bottom = int(data.get('bottom', 340))
        config.save_zone_config(left, top, right, bottom)
        return jsonify({'ok': True, 'message': 'Zone coordinates saved successfully'})
    except Exception as e:
        return jsonify({'ok': False, 'message': f'Error saving zone: {e}'}), 400

# ── Dashboard HTML ─────────────────────────────────────────────────────────────
DASHBOARD_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CSI Pulse — WiFi Heart Rate Monitor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#060b14;--card:#0d1829;--card2:#111f35;
  --accent:#00d4ff;--red:#ff4757;--green:#2ed573;--amber:#ffa502;
  --text:#e8f4ff;--muted:#4a7fa5;
  --glow:0 0 24px rgba(0,212,255,.45);
  --glow-red:0 0 20px rgba(255,71,87,.55);
}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;overflow-x:hidden}
body::before{content:'';position:fixed;inset:0;
  background-image:linear-gradient(rgba(0,212,255,.025) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(0,212,255,.025) 1px,transparent 1px);
  background-size:44px 44px;pointer-events:none;z-index:0}
.wrap{position:relative;z-index:1;max-width:1060px;margin:0 auto;padding:24px 18px}

/* ── Header ── */
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:28px;flex-wrap:wrap;gap:14px}
.logo{display:flex;align-items:center;gap:14px}
.logo-icon{width:48px;height:48px;background:linear-gradient(135deg,#ff4757,#ff6b81);
  border-radius:14px;display:flex;align-items:center;justify-content:center;
  font-size:24px;box-shadow:var(--glow-red);animation:hb 1.2s ease-in-out infinite}
@keyframes hb{0%,100%{transform:scale(1)}14%{transform:scale(1.18)}28%{transform:scale(1)}42%{transform:scale(1.1)}56%{transform:scale(1)}}
.logo h1{font-family:'Orbitron',monospace;font-size:1.05rem;font-weight:700;letter-spacing:3px;color:var(--accent)}
.logo p{font-size:.7rem;color:var(--muted);letter-spacing:1.5px;text-transform:uppercase}
.pill{display:flex;align-items:center;gap:8px;background:var(--card);
  border:1px solid rgba(0,212,255,.12);border-radius:999px;padding:8px 18px;
  font-size:.78rem;color:var(--muted)}
.dot{width:8px;height:8px;border-radius:50%;background:#333;transition:all .3s}
.dot.live{background:var(--green);box-shadow:0 0 8px var(--green);animation:blink 1.5s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.35}}

/* ── Big BPM card ── */
.bpm-card{
  background:linear-gradient(135deg,#0d1829,#111f35);
  border:1px solid rgba(0,212,255,.1);border-radius:28px;
  padding:44px 32px;text-align:center;margin-bottom:22px;
  position:relative;overflow:hidden}
.bpm-card::before{content:'';position:absolute;top:-50%;left:-50%;
  width:200%;height:200%;
  background:radial-gradient(ellipse at center,rgba(0,212,255,.045) 0%,transparent 68%);
  animation:spin-glow 10s linear infinite}
@keyframes spin-glow{from{transform:rotate(0)}to{transform:rotate(360deg)}}
.bpm-lbl{font-size:.75rem;letter-spacing:4px;text-transform:uppercase;color:var(--muted);margin-bottom:6px}
.bpm-num{font-family:'Orbitron',monospace;font-size:clamp(5rem,14vw,9rem);
  font-weight:900;line-height:1;color:var(--accent);text-shadow:var(--glow);
  transition:all .25s;position:relative;z-index:1}
.bpm-num.flash{animation:flash .3s ease}
@keyframes flash{0%{text-shadow:0 0 60px rgba(0,212,255,.95)}100%{text-shadow:var(--glow)}}
.bpm-unit{font-family:'Orbitron',monospace;font-size:1.4rem;color:var(--muted);
  letter-spacing:4px;margin-top:4px}

/* Warm-up progress */
#warmup{margin-top:18px;display:none}
#warmup p{font-size:.78rem;color:var(--muted);margin-bottom:6px}
.prog-track{height:6px;background:rgba(255,255,255,.07);border-radius:999px;overflow:hidden}
.prog-fill{height:100%;background:linear-gradient(90deg,var(--accent),#7c5cbf);
  border-radius:999px;transition:width .4s;width:0%}

/* Distress Warning Banner */
#distress-banner{display:none;background:var(--red);color:#fff;font-family:'Orbitron',monospace;
  font-size:1.05rem;font-weight:900;text-align:center;padding:15px;border-radius:18px;
  margin-bottom:20px;letter-spacing:2px;box-shadow:var(--glow-red);
  animation:distress-flash 1s infinite;border:1px solid rgba(255,255,255,.15)}
@keyframes distress-flash{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.75;transform:scale(.98)}}

/* Zone indicator */
#zone-wrap{margin:20px auto 0;max-width:420px;display:none}
.zone-labels{display:flex;justify-content:space-between;
  font-size:.68rem;color:var(--muted);margin-bottom:6px}
.zone-track{height:9px;border-radius:999px;
  background:linear-gradient(90deg,#2ed573 0%,#ffa502 55%,#ff4757 100%);position:relative}
.zone-pin{position:absolute;top:50%;transform:translate(-50%,-50%);
  width:18px;height:18px;background:#fff;border-radius:50%;
  border:2px solid var(--bg);box-shadow:0 0 10px rgba(255,255,255,.5);transition:left .6s ease}
.zone-name{font-size:.88rem;font-weight:600;margin-top:10px;transition:color .3s}

/* ── Presence row ── */
.presence-row{display:grid;grid-template-columns:repeat(2,1fr);gap:16px;margin-bottom:16px}
.gate-row{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:22px}
@media(max-width:768px){
  .gate-row{grid-template-columns:1fr}
}
.pcard{background:var(--card);border:1px solid rgba(0,212,255,.07);
  border-radius:20px;padding:22px;text-align:center;transition:all .4s}
.pcard.occupied{border-color:rgba(46,213,115,.35);background:rgba(46,213,115,.06);
  box-shadow:0 0 20px rgba(46,213,115,.12)}
.pcard.empty{border-color:rgba(74,127,165,.2)}
.pcard.moving{border-color:rgba(255,165,2,.35);background:rgba(255,165,2,.06);
  box-shadow:0 0 20px rgba(255,165,2,.12)}
.pcard.pir-active{border-color:rgba(255,165,2,.5);background:rgba(255,165,2,.07);
  box-shadow:0 0 18px rgba(255,165,2,.18);animation:pir-pulse 1.8s infinite}
@keyframes pir-pulse{0%,100%{box-shadow:0 0 18px rgba(255,165,2,.18)}50%{box-shadow:0 0 30px rgba(255,165,2,.4)}}
.pcard.sound-active{border-color:rgba(0,140,255,.5);background:rgba(0,140,255,.07);
  box-shadow:0 0 18px rgba(0,140,255,.18);animation:sound-pulse 1.8s infinite}
@keyframes sound-pulse{0%,100%{box-shadow:0 0 18px rgba(0,140,255,.18)}50%{box-shadow:0 0 30px rgba(0,140,255,.4)}}
.pcard.gate-open{border-color:rgba(46,213,115,.5);background:rgba(46,213,115,.08);
  box-shadow:0 0 20px rgba(46,213,115,.2)}
.pcard.gate-closed{border-color:rgba(255,71,87,.35);background:rgba(255,71,87,.04)}
.pcard-icon{font-size:2rem;margin-bottom:12px;display:inline-block}
.pcard-label{font-size:.65rem;letter-spacing:3px;text-transform:uppercase;
  color:var(--muted);margin-bottom:6px}
.pcard-val{font-family:'Orbitron',monospace;font-size:1.1rem;font-weight:700;
  color:var(--text);transition:color .3s}
.pcard.occupied .pcard-val{color:var(--green)}
.pcard.empty    .pcard-val{color:var(--muted)}
.pcard.moving   .pcard-val{color:var(--amber)}
.pcard.pir-active .pcard-val{color:var(--amber)}
.pcard.gate-open  .pcard-val{color:var(--green)}
.pcard.gate-closed .pcard-val{color:var(--red)}
/* HR paused banner */
#hr-paused{margin-top:12px;display:none;font-size:.82rem;color:var(--red);
  letter-spacing:1.5px;text-transform:uppercase;animation:blink 1.2s infinite}

/* ── Stats ── */
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:22px}
.sc{background:var(--card);border:1px solid rgba(0,212,255,.07);
  border-radius:18px;padding:20px;text-align:center}
.sc-lbl{font-size:.68rem;letter-spacing:2.5px;text-transform:uppercase;
  color:var(--muted);margin-bottom:8px}
.sc-val{font-family:'Orbitron',monospace;font-size:1.9rem;font-weight:700}
.sc.mn .sc-val{color:var(--green)}.sc.mx .sc-val{color:var(--amber)}.sc.av .sc-val{color:var(--accent)}

/* ── Chart ── */
.chart-card{background:var(--card);border:1px solid rgba(0,212,255,.07);
  border-radius:20px;padding:22px;margin-bottom:22px}
.chart-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}
.chart-title{font-size:.72rem;letter-spacing:2.5px;text-transform:uppercase;color:var(--muted)}
.chart-badge{font-size:.68rem;background:rgba(0,212,255,.1);color:var(--accent);
  border:1px solid rgba(0,212,255,.2);border-radius:999px;padding:3px 10px}

/* ── Camera feed card ── */
.cam-card{background:var(--card);border:1px solid rgba(0,212,255,.1);
  border-radius:20px;padding:20px;margin-bottom:22px;position:relative}
.cam-header{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.cam-title{font-size:.72rem;letter-spacing:2.5px;text-transform:uppercase;color:var(--muted)}
.cam-status{font-size:.72rem;padding:4px 12px;border-radius:999px;font-weight:600;
  border:1px solid;transition:all .3s}
.cam-status.person{background:rgba(46,213,115,.12);color:var(--green);border-color:rgba(46,213,115,.3)}
.cam-status.noperson{background:rgba(255,71,87,.1);color:var(--red);border-color:rgba(255,71,87,.25)}
.cam-wrap{position:relative;border-radius:12px;overflow:hidden;background:#000;
  border:2px solid rgba(0,212,255,.08);transition:border-color .4s}
.cam-wrap.person-border{border-color:rgba(46,213,115,.6);box-shadow:0 0 20px rgba(46,213,115,.2)}
.cam-wrap.noperson-border{border-color:rgba(255,71,87,.5);box-shadow:0 0 14px rgba(255,71,87,.15)}
.cam-wrap img{width:100%;display:block;border-radius:10px}
.cam-overlay{position:absolute;bottom:10px;left:50%;transform:translateX(-50%);
  background:rgba(0,0,0,.6);backdrop-filter:blur(6px);
  border-radius:999px;padding:5px 16px;font-size:.75rem;color:#fff;
  white-space:nowrap;pointer-events:none;transition:all .3s}
/* Detect button */
.detect-btn{display:block;width:100%;margin-top:14px;padding:13px;
  background:linear-gradient(135deg,#00d4ff,#0099cc);
  color:#060b14;font-family:'Orbitron',monospace;font-size:.85rem;font-weight:700;
  letter-spacing:2px;border:none;border-radius:12px;cursor:pointer;
  transition:all .2s;text-transform:uppercase}
.detect-btn:hover{transform:translateY(-2px);box-shadow:0 6px 20px rgba(0,212,255,.4)}
.detect-btn:active{transform:translateY(0);opacity:.85}
.detect-btn:disabled{background:#1a2a3a;color:#4a7fa5;cursor:not-allowed;transform:none;box-shadow:none}

/* ── Footer info ── */
.info{display:flex;justify-content:center;gap:28px;flex-wrap:wrap}
.ii{display:flex;align-items:center;gap:7px;font-size:.76rem;color:var(--muted)}
.ii span{color:var(--text);font-weight:500}
.badge{display:inline-flex;align-items:center;gap:5px;background:rgba(46,213,115,.1);
  color:var(--green);border:1px solid rgba(46,213,115,.2);border-radius:999px;
  padding:3px 10px;font-size:.7rem}

@media(max-width:560px){
  .stats{gap:10px}.bpm-card{padding:30px 16px}
  header{justify-content:center;text-align:center}
}
</style>
</head>
<body>
<div class="wrap">

  <!-- Distress Warning Banner -->
  <div id="distress-banner">🚨 EMERGENCY: DISTRESS SIGNAL DETECTED 🚨</div>

  <!-- Header -->
  <header>
    <div class="logo">
      <div class="logo-icon">❤️</div>
      <div>
        <h1>CSI PULSE</h1>
        <p>WiFi · Non-Contact · Heart Rate Monitor</p>
      </div>
    </div>
    <div class="pill">
      <div class="dot" id="dot"></div>
      <span id="status-txt">Connecting…</span>
    </div>
  </header>

  <!-- BPM card -->
  <div class="bpm-card">
    <div class="bpm-lbl">REAL-TIME HEART RATE</div>
    <div class="bpm-num" id="bpm">--</div>
    <div class="bpm-unit">BPM</div>
    <div id="hr-paused">⛔ HR sensing paused — no person detected</div>

    <div id="warmup">
      <p id="wu-txt">Collecting samples…</p>
      <div class="prog-track"><div class="prog-fill" id="prog"></div></div>
    </div>

    <div id="zone-wrap">
      <div class="zone-labels">
        <span>Low</span><span>Resting</span><span>Active</span><span>High</span>
      </div>
      <div class="zone-track"><div class="zone-pin" id="pin"></div></div>
      <div class="zone-name" id="zone-name"></div>
    </div>
  </div>

  <!-- CSI Presence & Movement row -->
  <div class="presence-row">
    <div class="pcard" id="occ-card">
      <div class="pcard-icon" id="occ-icon">🚶</div>
      <div class="pcard-label">PRESENCE (CSI)</div>
      <div class="pcard-val" id="occ-val">Detecting…</div>
    </div>
    <div class="pcard" id="mov-card">
      <div class="pcard-icon" id="mov-icon">🔵</div>
      <div class="pcard-label">MOVEMENT (CSI)</div>
      <div class="pcard-val" id="mov-val">Detecting…</div>
    </div>
  </div>

  <!-- PIR + Sound + Camera gate row -->
  <div class="gate-row">
    <div class="pcard" id="pir-card">
      <div class="pcard-icon" id="pir-icon">⚫</div>
      <div class="pcard-label">PIR MOTION</div>
      <div class="pcard-val" id="pir-val">Waiting…</div>
    </div>
    <div class="pcard" id="sound-card">
      <div class="pcard-icon" id="sound-icon">⚫</div>
      <div class="pcard-label">SOUND SENSOR</div>
      <div class="pcard-val" id="sound-val">Quiet</div>
    </div>
    <div class="pcard gate-closed" id="cam-card">
      <div class="pcard-icon" id="cam-icon">📷</div>
      <div class="pcard-label">FACE RECOGNITION</div>
      <div class="pcard-val" id="cam-val">Scanning…</div>
      <div style="font-size:.68rem;color:var(--muted);margin-top:4px" id="face-name-sub"></div>
    </div>
  </div>

  <!-- Camera Feed + Detect Button -->
  <div class="cam-card">
    <div class="cam-header">
      <div class="cam-title">📷 Live Camera — Face Recognition</div>
      <div class="cam-status noperson" id="cam-status-badge">⚫ Scanning…</div>
    </div>
    <div class="cam-wrap noperson-border" id="cam-wrap" style="position:relative;">
      <img id="cam-feed" src="/video_feed" alt="Camera feed" style="display:block;width:100%;" />
      <canvas id="zone-canvas" style="position:absolute;top:0;left:0;width:100%;height:100%;cursor:crosshair;display:none;z-index:10;"></canvas>
      <div class="cam-overlay" id="cam-overlay">🔴 HR Paused — Awaiting Known Face</div>
    </div>
    <div style="display:flex;gap:12px;margin-top:14px;flex-wrap:wrap;">
      <button class="detect-btn" id="detect-btn" onclick="runDetect()" style="flex:1;margin-top:0;">🔍 Scan Face Now</button>
      <button class="detect-btn" id="zone-mode-btn" onclick="enterZoneMode()" style="flex:1;margin-top:0;background:linear-gradient(135deg,#eccc68,#ffa502);color:#060b14;">🎨 Adjust Detection Zone</button>
    </div>
    <div id="zone-controls" style="display:none;gap:12px;margin-top:14px;">
      <button class="detect-btn" onclick="saveZone()" style="flex:1;margin-top:0;background:linear-gradient(135deg,#2ed573,#26af5f);">💾 Save Zone</button>
      <button class="detect-btn" onclick="cancelZoneMode()" style="flex:1;margin-top:0;background:#4a7fa5;color:#fff;">Cancel</button>
    </div>
  </div>

  <!-- Stats row -->
  <div class="stats">
    <div class="sc mn"><div class="sc-lbl">⬇ Min</div><div class="sc-val" id="s-min">--</div></div>
    <div class="sc av"><div class="sc-lbl">~ Average</div><div class="sc-val" id="s-avg">--</div></div>
    <div class="sc mx"><div class="sc-lbl">⬆ Max</div><div class="sc-val" id="s-max">--</div></div>
  </div>


  <!-- Chart -->
  <div class="chart-card">
    <div class="chart-hdr">
      <div class="chart-title">📈 BPM History (last 2 min)</div>
      <div class="chart-badge" id="reading-count">0 readings</div>
    </div>
    <canvas id="chart" height="90"></canvas>
  </div>

  <!-- Footer info -->
  <div class="info">
    <div class="ii">🛰 Technology: <span>802.11n CSI</span></div>
    <div class="ii">🤖 Model: <span>CNN Multitask (Pretrained)</span></div>
    <div class="ii">📡 Sensor: <span>ESP32-S3 × 2</span></div>
    <div class="ii"><div class="badge">✅ Non-Contact</div></div>
  </div>

</div><!-- /wrap -->

<script>
// ── Chart setup ──────────────────────────────────────────────────────────────
let chart = null;
if (typeof Chart !== 'undefined') {
  const ctx = document.getElementById('chart').getContext('2d');
  const gradient = ctx.createLinearGradient(0, 0, 0, 220);
  gradient.addColorStop(0,  'rgba(0,212,255,0.35)');
  gradient.addColorStop(1,  'rgba(0,212,255,0.00)');

  chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [{
        label: 'BPM',
        data: [],
        borderColor:     '#00d4ff',
        backgroundColor: gradient,
        borderWidth:     2.5,
        pointRadius:     0,
        tension:         0.4,
        fill:            true,
      }]
    },
    options: {
      responsive: true,
      animation: { duration: 300 },
      plugins: { legend: { display: false } },
      scales: {
        x: { display: false },
        y: {
          min: 40, max: 140,
          grid:  { color: 'rgba(255,255,255,0.04)' },
          ticks: { color: '#4a7fa5', font: { size: 11 } }
        }
      }
    }
  });
} else {
  console.warn("Chart.js library not loaded. Visualization disabled (offline mode active).");
}

// ── Zone helper ───────────────────────────────────────────────────────────────
function getZone(bpm) {
  if (bpm < 60)  return { name: '🔵 Low',     color: '#00d4ff', pct: (bpm/60)*20 };
  if (bpm < 80)  return { name: '🟢 Resting',  color: '#2ed573', pct: 20 + ((bpm-60)/20)*30 };
  if (bpm < 100) return { name: '🟡 Active',   color: '#ffa502', pct: 50 + ((bpm-80)/20)*30 };
  return             { name: '🔴 High',     color: '#ff4757', pct: Math.min(98, 80 + ((bpm-100)/40)*20) };
}

// ── Detect button ─────────────────────────────────────────────────────────────
async function runDetect() {
  const btn = document.getElementById('detect-btn');
  btn.disabled = true;
  btn.textContent = '⏳ Detecting...';
  try {
    await fetch('/api/detect', { method: 'POST' });
  } catch(e) {}
  // Re-enable after 3 s (detection takes ~0.5 s but give UI breathing room)
  setTimeout(() => {
    btn.disabled = false;
    btn.textContent = '🔍 Detect Person Now';
  }, 3000);
}

// ── Poll loop ─────────────────────────────────────────────────────────────────
let prevBpm = 0;
async function poll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    if (d.zone_left !== undefined) {
      savedZone = { left: d.zone_left, top: d.zone_top, right: d.zone_right, bottom: d.zone_bottom };
    }

    // Status pill
    document.getElementById('dot').className = 'dot' + (d.status === 'Live' ? ' live' : '');
    document.getElementById('status-txt').textContent = d.status;

    // ── Distress alarm banner ──────────────────────────────
    const distressBanner = document.getElementById('distress-banner');
    if (d.distress_active) {
      distressBanner.style.display = 'block';
    } else {
      distressBanner.style.display = 'none';
    }

    // ── PIR card ──────────────────────────────────────────
    const pirCard = document.getElementById('pir-card');
    const pirIcon = document.getElementById('pir-icon');
    const pirVal  = document.getElementById('pir-val');
    if (d.pir_raw) {
      pirCard.className   = 'pcard pir-active';
      pirIcon.textContent = '🔴';
      pirVal.textContent  = 'Sensing Motion!';
    } else if (d.pir_triggered) {
      pirCard.className   = 'pcard pir-active';
      pirIcon.textContent = '🟡';
      pirVal.textContent  = 'Latch Active (30s)';
    } else {
      pirCard.className   = 'pcard empty';
      pirIcon.textContent = '⚫';
      pirVal.textContent  = 'No Motion';
    }

    // ── Sound card ────────────────────────────────────────
    const sndCard = document.getElementById('sound-card');
    const sndIcon = document.getElementById('sound-icon');
    const sndVal  = document.getElementById('sound-val');
    if (d.sound_triggered) {
      sndCard.className   = 'pcard sound-active';
      sndIcon.textContent = '🔊';
      sndVal.textContent  = 'LOUD NOISE!';
    } else {
      sndCard.className   = 'pcard empty';
      sndIcon.textContent = '⚫';
      sndVal.textContent  = 'Quiet';
    }

    // ── Camera / Face-recognition gate status ────────────────
    const camWrap      = document.getElementById('cam-wrap');
    const camBadge     = document.getElementById('cam-status-badge');
    const camOverlay   = document.getElementById('cam-overlay');
    const camCard2     = document.getElementById('cam-card');
    const camIcon2     = document.getElementById('cam-icon');
    const camVal2      = document.getElementById('cam-val');
    const faceNameSub  = document.getElementById('face-name-sub');
    const hrPausedBanner = document.getElementById('hr-paused');
    const recName = d.recognized_name || '';

    if (d.person_detected && recName) {
      // ✅ Known face recognised
      camWrap.className      = 'cam-wrap person-border';
      camBadge.className     = 'cam-status person';
      camBadge.textContent   = `🟢 ${recName}`;
      camOverlay.textContent = `🟢 KNOWN: ${recName.toUpperCase()} — STANDING BESIDE BOX (HR ACTIVE)`;
      camOverlay.style.background = 'rgba(0,60,20,.75)';
      if (camCard2)  {
        camCard2.className     = 'pcard gate-open';
        camIcon2.textContent   = '🟢';
        camVal2.textContent    = recName;
        if (faceNameSub) faceNameSub.textContent = 'Identity confirmed';
      }
      hrPausedBanner.style.display = 'none';
    } else if (!d.person_detected && recName === 'Unknown') {
      // ⛔ Face detected but unknown
      camWrap.className      = 'cam-wrap noperson-border';
      camBadge.className     = 'cam-status noperson';
      camBadge.textContent   = '🔴 Unknown Person';
      camOverlay.textContent = '🔴 UNKNOWN FACE — HR PAUSED';
      camOverlay.style.background = 'rgba(80,0,0,.85)';
      if (camCard2)  {
        camCard2.className     = 'pcard gate-closed';
        camIcon2.textContent   = '🚫';
        camVal2.textContent    = 'Unknown';
        if (faceNameSub) faceNameSub.textContent = 'Not in system';
      }
      hrPausedBanner.style.display = 'block';
    } else {
      // No face / scanning
      camWrap.className      = 'cam-wrap noperson-border';
      camBadge.className     = 'cam-status noperson';
      camBadge.textContent   = '⚫ No Face';
      camOverlay.textContent = '📦 Box zone set — stand beside it';
      camOverlay.style.background = 'rgba(13,24,41,.85)';
      if (camCard2)  {
        camCard2.className     = 'pcard gate-closed';
        camIcon2.textContent   = '📷';
        camVal2.textContent    = 'Scanning…';
        if (faceNameSub) faceNameSub.textContent = '';
      }
      hrPausedBanner.style.display = 'block';
    }

    // Only show BPM data when HR gate is open
    if (d.hr_active && d.bpm > 0) {
      // BPM number
      const el = document.getElementById('bpm');
      el.textContent = d.bpm.toFixed(1);
      if (Math.abs(d.bpm - prevBpm) > 0.5) {
        el.classList.remove('flash');
        void el.offsetWidth;
        el.classList.add('flash');
      }
      prevBpm = d.bpm;

      // ── Presence card ──
      const occCard = document.getElementById('occ-card');
      const occIcon = document.getElementById('occ-icon');
      const occVal  = document.getElementById('occ-val');
      if (d.occupancy === 1) {
        occCard.className = 'pcard occupied';
        occIcon.textContent = '🟢';
        occVal.textContent  = 'Person Detected';
      } else {
        occCard.className = 'pcard empty';
        occIcon.textContent = '⚫';
        occVal.textContent  = 'Area Empty';
      }

      // ── Movement card ──
      const movCard = document.getElementById('mov-card');
      const movIcon = document.getElementById('mov-icon');
      const movVal  = document.getElementById('mov-val');
      if (d.movement === 1) {
        movCard.className = 'pcard moving';
        movIcon.textContent = '🟡';
        movVal.textContent  = 'Moving';
      } else {
        movCard.className = 'pcard';
        movIcon.textContent = '🔵';
        movVal.textContent  = 'Still / Resting';
      }

      // Warmup / zone toggle
      document.getElementById('warmup').style.display   = 'none';
      document.getElementById('zone-wrap').style.display = 'block';

      // Zone
      const z = getZone(d.bpm);
      document.getElementById('pin').style.left      = z.pct + '%';
      document.getElementById('zone-name').textContent = z.name;
      document.getElementById('zone-name').style.color  = z.color;

      // Stats
      document.getElementById('s-min').textContent = d.min_bpm || '--';
      document.getElementById('s-avg').textContent = d.avg_bpm || '--';
      document.getElementById('s-max').textContent = d.max_bpm || '--';

      // Chart
      const hist = d.history;
      if (chart) {
        chart.data.labels   = hist.map((_, i) => i);
        chart.data.datasets[0].data = hist;
        chart.update('none');
      }
      document.getElementById('reading-count').textContent = hist.length + ' readings';

    } else {
      // Warmup or gate closed
      const pct = Math.min(100, (d.samples / 400) * 100);
      document.getElementById('bpm').textContent         = '--';
      document.getElementById('warmup').style.display    = 'block';
      document.getElementById('zone-wrap').style.display = 'none';
      if (!d.hr_active && d.samples >= 400) {
        document.getElementById('wu-txt').textContent = '⛔ HR paused — waiting for person…';
        document.getElementById('prog').style.width   = '100%';
      } else {
        document.getElementById('wu-txt').textContent = `Collecting ${d.samples}/400 packets…`;
        document.getElementById('prog').style.width   = pct + '%';
      }
    }
  } catch(e) { /* ignore */ }
}

poll();
setInterval(poll, 500);

// ── Web Zone Configurator ──
const canvas = document.getElementById('zone-canvas');
const ctx = canvas.getContext('2d');
let drawing = false;
let startX = 0, startY = 0;
let currentX = 0, currentY = 0;
let savedZone = { left: 220, top: 140, right: 420, bottom: 340 };
let isZoneMode = false;

// Mouse events on canvas
canvas.addEventListener('mousedown', (e) => {
  if (!isZoneMode) return;
  drawing = true;
  const rect = canvas.getBoundingClientRect();
  startX = e.clientX - rect.left;
  startY = e.clientY - rect.top;
  currentX = startX;
  currentY = startY;
});

canvas.addEventListener('mousemove', (e) => {
  if (!drawing) return;
  const rect = canvas.getBoundingClientRect();
  currentX = e.clientX - rect.left;
  currentY = e.clientY - rect.top;
  redraw();
});

canvas.addEventListener('mouseup', () => {
  drawing = false;
});

// Touch support for mobile devices
canvas.addEventListener('touchstart', (e) => {
  if (!isZoneMode) return;
  drawing = true;
  const rect = canvas.getBoundingClientRect();
  const touch = e.touches[0];
  startX = touch.clientX - rect.left;
  startY = touch.clientY - rect.top;
  currentX = startX;
  currentY = startY;
});

canvas.addEventListener('touchmove', (e) => {
  if (!drawing) return;
  const rect = canvas.getBoundingClientRect();
  const touch = e.touches[0];
  currentX = touch.clientX - rect.left;
  currentY = touch.clientY - rect.top;
  redraw();
});

canvas.addEventListener('touchend', () => {
  drawing = false;
});

function redraw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#00d4ff';
  ctx.lineWidth = 3;
  ctx.setLineDash([8, 4]);
  ctx.strokeRect(startX, startY, currentX - startX, currentY - startY);
}

function enterZoneMode() {
  isZoneMode = true;
  canvas.style.display = 'block';
  document.getElementById('zone-controls').style.display = 'flex';
  document.getElementById('zone-mode-btn').style.display = 'none';
  document.getElementById('detect-btn').style.display = 'none';
  
  canvas.width = canvas.clientWidth;
  canvas.height = canvas.clientHeight;
  
  const scaleX = canvas.width / 640;
  const scaleY = canvas.height / 480;
  
  startX = savedZone.left * scaleX;
  startY = savedZone.top * scaleY;
  currentX = savedZone.right * scaleX;
  currentY = savedZone.bottom * scaleY;
  redraw();
}

function cancelZoneMode() {
  isZoneMode = false;
  canvas.style.display = 'none';
  document.getElementById('zone-controls').style.display = 'none';
  document.getElementById('zone-mode-btn').style.display = 'block';
  document.getElementById('detect-btn').style.display = 'block';
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

async function saveZone() {
  const scaleX = 640 / canvas.width;
  const scaleY = 480 / canvas.height;
  
  const rawLeft = Math.round(Math.min(startX, currentX) * scaleX);
  const rawTop = Math.round(Math.min(startY, currentY) * scaleY);
  const rawRight = Math.round(Math.max(startX, currentX) * scaleX);
  const rawBottom = Math.round(Math.max(startY, currentY) * scaleY);
  
  if (Math.abs(rawRight - rawLeft) < 20 || Math.abs(rawBottom - rawTop) < 20) {
    alert("Please drag and draw a larger rectangle box!");
    return;
  }

  try {
    const r = await fetch('/api/save_zone', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ left: rawLeft, top: rawTop, right: rawRight, bottom: rawBottom })
    });
    const d = await r.json();
    if (d.ok) {
      alert("Target Detection Zone saved successfully!");
      cancelZoneMode();
    } else {
      alert("Error saving: " + d.message);
    }
  } catch (e) {
    alert("Network error. Could not save zone coordinates.");
  }
}
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(DASHBOARD_HTML)

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CSI Heart Rate Dashboard')
    parser.add_argument('-p', '--port', required=True, help='Serial port (e.g. /dev/ttyACM0)')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind (default: 0.0.0.0)')
    parser.add_argument('--web-port', default=5000, type=int, help='Web port (default: 5000)')
    args = parser.parse_args()

    _model_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'csi_multitask_model.onnx')
    print(f"Loading pretrained CNN model: {_model_file} …")
    _sess       = ort.InferenceSession(_model_file)
    _ort_outs   = [o.name for o in _sess.get_outputs()]
    _hr_idx     = len(_ort_outs) - 1  # hr_out is last
    print(f"Model loaded ✅  HR output: '{_ort_outs[_hr_idx]}'")

    # ── Start PIR + Camera gate (requires camera_person_gate.py + RPi.GPIO on Pi) ─
    if GATE_AVAILABLE:
        _gate.start_gate()
        print("📷  Camera/PIR gate started (GPIO 17 default)")
    else:
        print("⚠️   camera_person_gate.py not found — gate disabled (HR always on)")

    t = threading.Thread(target=csi_reader, args=(args.port, _sess, _hr_idx), daemon=True)
    t.start()

    print(f"\n🫀  CSI Pulse Dashboard running!")
    print(f"   Open browser → http://0.0.0.0:{args.web_port}")
    print(f"   Or from another device → http://<pi-ip>:{args.web_port}\n")
    app.run(host=args.host, port=args.web_port, threaded=True)
