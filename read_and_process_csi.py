#!/usr/bin/env python3
# -*-coding:utf-8-*-

# Copyright 2021 Espressif Systems (Shanghai) PTE LTD
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

###
# Modified by Nick Bild
# September 2025
# * Eliminate the graphical interface and calculate amplitude values for each carrier.
# * Add data preprocessing steps from Pulse-Fi paper.
# * Predict heart rate using LSTM model.
###

# FIX: Added try/except around csi_data_len to handle corrupted serial lines.

import sys
import os
import csv
import json
import argparse
import numpy as np
import serial
from io import StringIO
import ast
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.stats import kurtosis, skew
from typing import List, Tuple, Optional, Dict, Any
try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False
    print("[WARN] pywt not installed -- DWT features disabled. Run: pip install PyWavelets")

# Use onnxruntime for inference -- works on Python 3.13 / Raspberry Pi ARM64
try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False
    print("[ERROR] onnxruntime not installed. Run: pip install onnxruntime")


COLLECT_TRAINING_DATA = False

# Reduce displayed waveforms to avoid display freezes
CSI_VAID_SUBCARRIER_INTERVAL = 1
csi_vaid_subcarrier_len = 0

CSI_DATA_INDEX = 200  # buffer size
CSI_DATA_COLUMNS = 490
DATA_COLUMNS_NAMES_C5C6 = ["type", "id", "mac", "rssi", "rate", "noise_floor", "fft_gain", "agc_gain", "channel", "local_timestamp", "sig_len", "rx_state", "len", "first_word", "data"]
DATA_COLUMNS_NAMES = ["type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth", "smoothing", "not_sounding", "aggregation", "stbc", "fec_coding",
                      "sgi", "noise_floor", "ampdu_cnt", "channel", "secondary_channel", "local_timestamp", "ant", "sig_len", "rx_state", "len", "first_word", "data"]

csi_data_array = np.zeros(
    [CSI_DATA_INDEX, CSI_DATA_COLUMNS], dtype=np.float64)
csi_data_phase = np.zeros([CSI_DATA_INDEX, CSI_DATA_COLUMNS], dtype=np.float64)
csi_data_complex = np.zeros([CSI_DATA_INDEX, CSI_DATA_COLUMNS], dtype=np.complex64)
agc_gain_data = np.zeros([CSI_DATA_INDEX], dtype=np.float64)
fft_gain_data = np.zeros([CSI_DATA_INDEX], dtype=np.float64)
fft_gains = []
agc_gains = []


# -- Model & buffer config -------------------------------------------------
# Pretrained multitask CNN (Kaggle: csi_multitask_model)
# Input : (1, 400, 30)  — 400 packets × [15 amp + 15 phase] subcarriers
# Outputs: occupancy_out, movement_out, hr_out  (we use hr_out only)
ML_BUFFER_LEN    = 400   # packets per ML window (must match training: 400)
RAW_BUFFER_LEN   = 400   # keep same size for FFT fallback
N_SUBCARRIERS    = 192   # raw ESP32 subcarriers per packet
N_MODEL_SC       = 15    # subcarriers selected for model (matches dataset)
N_MODEL_FEATURES = 30    # 15 amp + 15 phase
EMA_ALPHA        = 0.20  # EMA smoothing factor
MEDIAN_WINDOW    = 5     # median filter window for FFT estimates

if COLLECT_TRAINING_DATA:
    train = open("training_data.txt", 'w')
else:
    if not HAS_ORT:
        raise RuntimeError("onnxruntime not installed. Run: pip install onnxruntime")

    # -- Pretrained multitask CNN (no personal training required) ---------
    _model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "csi_multitask_model.onnx")
    if not os.path.exists(_model_path):
        # Fall back to old model if multitask not found
        _model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "csi_hr.onnx")
        print("[WARN] csi_multitask_model.onnx not found, falling back to csi_hr.onnx")

    ort_session      = ort.InferenceSession(_model_path)
    _ort_input_name  = ort_session.get_inputs()[0].name
    # Multitask model has 3 outputs: [occupancy, movement, hr]
    # hr_out is always the last output
    _ort_outputs     = [o.name for o in ort_session.get_outputs()]
    _hr_out_idx      = len(_ort_outputs) - 1   # index of hr_out
    _model_shape     = ort_session.get_inputs()[0].shape
    print("[INFO] ONNX model loaded:", _model_path)
    print("[INFO] Input shape:", _model_shape)
    print("[INFO] Outputs:", _ort_outputs)
    print("[INFO] Using output index", _hr_out_idx, "(", _ort_outputs[_hr_out_idx], ") for HR")


def onnx_predict(feat_np: np.ndarray) -> float:
    """Run one inference pass. Returns HR in BPM from hr_out head."""
    results = ort_session.run(
        None,   # run all outputs
        {_ort_input_name: feat_np.astype(np.float32)}
    )
    return float(results[_hr_out_idx][0][0])


def fft_bpm_estimate(amp_buffer: np.ndarray, fs: float = 20.0) -> float:
    """
    Estimate heart rate directly from CSI amplitude using FFT.
    amp_buffer : shape (T, n_subcarriers)
    fs         : CSI packet sampling rate in Hz
    Returns    : heart rate in BPM
    """
    # Average across subcarriers -> single 1-D signal
    signal = amp_buffer.mean(axis=1).astype(np.float64)

    # Remove DC offset
    signal -= signal.mean()

    # Bandpass filter: 0.8 Hz (48 BPM) to 3.33 Hz (200 BPM)
    nyq = fs / 2.0
    try:
        b, a = butter(3, [0.8 / nyq, 3.33 / nyq], btype='band')
        signal = filtfilt(b, a, signal)
    except Exception:
        pass

    # Apply Hanning window to reduce spectral leakage
    signal *= np.hanning(len(signal))

    # FFT with zero-padding for finer frequency resolution
    n = len(signal)
    n_fft = max(2 ** int(np.ceil(np.log2(n))) * 4, 512)  # 4x zero-pad
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(np.fft.rfft(signal, n=n_fft)) ** 2

    # Only look in heart rate band: 0.8 - 3.33 Hz
    mask = (freqs >= 0.8) & (freqs <= 3.33)
    if not mask.any():
        return 0.0

    peak_freq = freqs[mask][np.argmax(power[mask])]
    return peak_freq * 60.0  # Hz -> BPM

def parse_csi_amplitudes(csi_str):
    """Parse raw CSI string into amplitude vector."""
    values = ast.literal_eval(csi_str)
    complex_pairs = np.array(values).reshape(-1, 2)
    csi_complex = complex_pairs[:, 1] + 1j * complex_pairs[:, 0]
    return np.abs(csi_complex)


def parse_csi_amp_phase(csi_str, n_sc: int = N_MODEL_SC):
    """
    Parse raw CSI string and return a 30-feature vector:
      [amp_0..amp_14, phase_0..phase_14]
    Selects n_sc evenly-spaced subcarriers (matches training dataset).
    """
    values = ast.literal_eval(csi_str)
    complex_pairs = np.array(values).reshape(-1, 2)
    csi_complex = complex_pairs[:, 1] + 1j * complex_pairs[:, 0]
    amplitudes = np.abs(csi_complex)
    phases     = np.angle(csi_complex)
    total_sc = len(amplitudes)
    if total_sc < n_sc:
        # pad if fewer subcarriers than expected
        amplitudes = np.pad(amplitudes, (0, n_sc - total_sc))
        phases     = np.pad(phases,     (0, n_sc - total_sc))
        indices    = np.arange(n_sc)
    else:
        indices = np.linspace(0, total_sc - 1, n_sc, dtype=int)
    amp_sel   = amplitudes[indices]
    phase_sel = phases[indices]
    return np.concatenate([amp_sel, phase_sel]).astype(np.float32)  # shape (30,)


def _minmax_norm(x):
    """Normalise array to [-1, 1] (mirrors MATLAB normalize range [-1 1])."""
    xmin, xmax = x.min(), x.max()
    if xmax - xmin < 1e-10:
        return np.zeros_like(x)
    return 2.0 * (x - xmin) / (xmax - xmin) - 1.0


def _minmax_01(x):
    """Normalise array to [0, 1] (mirrors MATLAB normalize range [0 1])."""
    xmin, xmax = x.min(), x.max()
    if xmax - xmin < 1e-10:
        return np.zeros_like(x)
    return (x - xmin) / (xmax - xmin)


def extract_features(amp_buffer: np.ndarray, fs: float = 20.0, n_sc: int = N_SUBCARRIERS) -> np.ndarray:
    """
    Replicate the MATLAB FeatureExtractor logic in Python.
    amp_buffer : shape (T, total_subcarriers)  — T rows of amplitude vectors
    Returns a flat feature vector of length 81.

    Feature layout (mirrors HeartRateDataset.csv):
      [0:n_sc]        CD1 std   per subcarrier   (DWT level-1 detail)
      [n_sc:2*n_sc]   CD2 std
      [2*n_sc:3*n_sc] CD3 std
      [3*n_sc:4*n_sc] CD4 std
      [4*n_sc:5*n_sc] CD1 mean
      [5*n_sc:6*n_sc] CD2 mean
      [6*n_sc:7*n_sc] CD3 mean
      [7*n_sc:8*n_sc] CD4 mean
      [8*n_sc:9*n_sc] Approx mean
      [9*n_sc:10*n_sc]Approx var
      [10*n_sc:11*n_sc] amp mean
      [11*n_sc:12*n_sc] amp var
      [12*n_sc:13*n_sc] kurtosis
      [13*n_sc:14*n_sc] skewness        (14*n_sc = 140 for n_sc=10 ... trimmed to 81)
      [14*n_sc]       dominant freq
      [14*n_sc+1:14*n_sc+1+n_sc] spectrum std
      [14*n_sc+1+n_sc] breathing-rate estimate
    NOTE: the dataset uses exactly 10 subcarriers, giving 14*10+12 = 152 raw features.
    The HeartRateDataset has 81 — we use the first 81 values of this vector.
    """
    T, total_sc = amp_buffer.shape

    # Select n_sc evenly-spaced subcarriers (matches typical CSI subcarrier selection)
    indices = np.linspace(0, total_sc - 1, n_sc, dtype=int)
    sc_data = amp_buffer[:, indices]  # shape (T, n_sc)

    # --- Normalise the whole window to [-1, 1] (setCSIWindow step) ---
    sc_norm = _minmax_norm(sc_data)

    if HAS_PYWT:
        CD1_std  = np.zeros(n_sc)
        CD2_std  = np.zeros(n_sc)
        CD3_std  = np.zeros(n_sc)
        CD4_std  = np.zeros(n_sc)
        CD1_mean = np.zeros(n_sc)
        CD2_mean = np.zeros(n_sc)
        CD3_mean = np.zeros(n_sc)
        CD4_mean = np.zeros(n_sc)
        Ap_mean  = np.zeros(n_sc)
        Ap_var   = np.zeros(n_sc)

        for i in range(n_sc):
            col = sc_norm[:, i]
            # 4-level Daubechies-2 wavelet decomposition (wavedec …,'db2')
            coeffs = pywt.wavedec(col, 'db2', level=4)
            approx, cd4, cd3, cd2, cd1 = coeffs  # pywt order: [cA4, cD4, cD3, cD2, cD1]
            cd1n = _minmax_01(cd1)
            cd2n = _minmax_01(cd2)
            cd3n = _minmax_01(cd3)
            cd4n = _minmax_01(cd4)
            apn  = _minmax_01(approx)
            CD1_std[i]  = cd1n.std()
            CD2_std[i]  = cd2n.std()
            CD3_std[i]  = cd3n.std()
            CD4_std[i]  = cd4n.std()
            CD1_mean[i] = cd1n.mean()
            CD2_mean[i] = cd2n.mean()
            CD3_mean[i] = cd3n.mean()
            CD4_mean[i] = cd4n.mean()
            Ap_mean[i]  = apn.mean()
            Ap_var[i]   = apn.var()
    else:
        # Fallback: zeros for DWT features if pywt not installed
        CD1_std = CD2_std = CD3_std = CD4_std = np.zeros(n_sc)
        CD1_mean = CD2_mean = CD3_mean = CD4_mean = np.zeros(n_sc)
        Ap_mean = Ap_var = np.zeros(n_sc)

    # Statistical time-domain features (per subcarrier)
    amp_mean = sc_norm.mean(axis=0)
    amp_var  = sc_norm.var(axis=0)
    amp_kurt = np.array([kurtosis(sc_norm[:, i]) for i in range(n_sc)])
    amp_skew = np.array([skew(sc_norm[:, i])     for i in range(n_sc)])

    # Frequency-domain features (on mean of selected subcarriers)
    mean_sig = sc_norm.mean(axis=1)  # shape (T,)
    n_fft = 2 ** int(np.ceil(np.log2(T)))
    X = np.fft.fft(mean_sig, n=n_fft)
    X_norm = X / (np.abs(X).max() + 1e-10)
    psd = np.abs(np.fft.fftshift(X_norm))
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))
    pos_mask = freqs >= 0
    psd_pos  = psd[pos_mask]
    freqs_pos = freqs[pos_mask]
    dom_freq = freqs_pos[np.argmax(psd_pos)]
    spec_std = psd_pos.std()
    breath_est = round(60.0 * dom_freq)

    # Concatenate everything (matches MATLAB order)
    feat = np.concatenate([
        CD1_std, CD2_std, CD3_std, CD4_std,
        CD1_mean, CD2_mean, CD3_mean, CD4_mean,
        Ap_mean, Ap_var,
        amp_mean, amp_var, amp_kurt, amp_skew,
        [dom_freq], np.full(n_sc, spec_std), [breath_est]
    ])

    # The training CSV has exactly 81 features — truncate/pad to match
    feat = feat[:81]
    if len(feat) < 81:
        feat = np.pad(feat, (0, 81 - len(feat)))
    return feat.astype(np.float32)


def remove_dc(signal, fs, lowcut=2.0, highcut=5.0, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='bandpass')
    filtered = filtfilt(b, a, signal)
    return filtered


def butter_bandpass_filter(signal: np.ndarray,
                           lowcut: float,
                           highcut: float,
                           fs: float,
                           order: int = 3) -> np.ndarray:
    x = np.asarray(signal, dtype=float).copy()
    if x.size == 0:
        return x
    nyq = 0.5 * fs
    if not (0 < lowcut < highcut < nyq):
        raise ValueError(f"Invalid bandpass: low={lowcut}, high={highcut}, Nyquist={nyq}")
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, x)


def savitzky_golay_smooth(signal: np.ndarray,
                          window_length: int = 15,
                          polyorder: int = 3) -> np.ndarray:
    x = np.asarray(signal, dtype=float).copy()
    n = x.size
    if n == 0:
        return x
    wl = int(window_length)
    if wl % 2 == 0:
        wl += 1
    if wl < (polyorder + 2):
        raise ValueError("window_length too small for polyorder")
    if wl >= n:
        wl_candidate = n - 1
        if wl_candidate % 2 == 0:
            wl_candidate -= 1
        if wl_candidate < (polyorder + 2):
            return x
        wl = wl_candidate
    return savgol_filter(x, wl, polyorder)


def csi_data_read_parse(port: str, csv_writer, log_file_fd, callback=None):
    global fft_gains, agc_gains
    ser = serial.Serial(port=port, baudrate=921600, bytesize=8, parity='N', stopbits=1)
    count = 0
    if ser.isOpen():
        print("open success")
    else:
        print("open failed")
        return

    frame_num = 0
    shaped_data = []
    while True:
        frame_num += 1

        strings = str(ser.readline())
        if not strings:
            break
        strings = strings.lstrip('b\'').rstrip('\\r\\n\'')
        index = strings.find('CSI_DATA')

        if index == -1:
            log_file_fd.write(strings + '\n')
            log_file_fd.flush()
            continue

        csv_reader = csv.reader(StringIO(strings))
        csi_data = next(csv_reader)

        # ── FIX: handle corrupted/malformed serial lines ──────────────────────
        try:
            csi_data_len = int(csi_data[-3])
        except (ValueError, IndexError):
            log_file_fd.write("malformed line skipped: " + strings + '\n')
            log_file_fd.flush()
            continue
        # ─────────────────────────────────────────────────────────────────────

        if len(csi_data) != len(DATA_COLUMNS_NAMES) and len(csi_data) != len(DATA_COLUMNS_NAMES_C5C6):
            log_file_fd.write("element number is not equal\n")
            log_file_fd.write(strings + '\n')
            log_file_fd.flush()
            continue

        try:
            csi_raw_data = json.loads(csi_data[-1])
        except json.JSONDecodeError:
            log_file_fd.write("data is incomplete\n")
            log_file_fd.write(strings + '\n')
            log_file_fd.flush()
            continue

        if csi_data_len != len(csi_raw_data):
            log_file_fd.write("csi_data_len is not equal\n")
            log_file_fd.write(strings + '\n')
            log_file_fd.flush()
            continue

        fft_gain = int(csi_data[6])
        agc_gain = int(csi_data[7])

        fft_gains.append(fft_gain)
        agc_gains.append(agc_gain)

        csv_writer.writerow(csi_data)

        ###
        # Pulse-Fi CSI data processing steps.
        ###

        # Step 1: Amplitude conversion.
        amplitudes = parse_csi_amplitudes(csi_data[24])
        # Step 2: Stationary Noise Removal.
        dc_removed = remove_dc(amplitudes, fs=20.0)
        # Step 3: Pulse extraction.
        bandpassed = butter_bandpass_filter(dc_removed, 0.8, 2.17, 20.0, order=3)
        # Step 4: Pulse shaping.
        shaped = savitzky_golay_smooth(bandpassed, window_length=15, polyorder=3)

        if COLLECT_TRAINING_DATA:
            train.write(','.join(map(str, shaped)) + '\n')
        else:
            # -- Inference pipeline --
            # Feature buffer: stores 30-feature vectors [15 amp + 15 phase]
            if not hasattr(csi_data_read_parse, '_feat_buffer'):
                csi_data_read_parse._feat_buffer  = []
                csi_data_read_parse._amp_buffer   = []   # for FFT fallback
                csi_data_read_parse._ml_ema       = None
                csi_data_read_parse._fft_ema      = None
                csi_data_read_parse._bpm_history  = []

            # Parse both amplitude and phase for the pretrained CNN
            try:
                feat_vec = parse_csi_amp_phase(csi_data[24], N_MODEL_SC)  # (30,)
            except Exception:
                feat_vec = np.zeros(N_MODEL_FEATURES, dtype=np.float32)

            csi_data_read_parse._feat_buffer.append(feat_vec)
            csi_data_read_parse._amp_buffer.append(
                np.array(shaped[:N_SUBCARRIERS] if len(shaped) >= N_SUBCARRIERS
                         else np.pad(shaped, (0, N_SUBCARRIERS - len(shaped))),
                         dtype=np.float32))

            # Keep only last ML_BUFFER_LEN packets
            csi_data_read_parse._feat_buffer = \
                csi_data_read_parse._feat_buffer[-ML_BUFFER_LEN:]
            csi_data_read_parse._amp_buffer = \
                csi_data_read_parse._amp_buffer[-RAW_BUFFER_LEN:]

            n_buffered = len(csi_data_read_parse._feat_buffer)
            if n_buffered < ML_BUFFER_LEN:
                print("Buffering CSI packets: {0}/{1}".format(
                    n_buffered, ML_BUFFER_LEN))
            else:
                # ── PRIMARY: Pretrained multitask CNN ──────────────────────
                # Stack into (400, 30), normalize per-window, run inference
                ml_window = np.stack(csi_data_read_parse._feat_buffer,
                                     axis=0)  # (400, 30)
                # Per-window z-score normalisation (avoids environment drift)
                w_mean = ml_window.mean()
                w_std  = ml_window.std() + 1e-8
                ml_window = (ml_window - w_mean) / w_std
                inp = ml_window[np.newaxis, ...].astype(np.float32)  # (1, 400, 30)
                ml_bpm = onnx_predict(inp)
                ml_bpm = max(40.0, min(200.0, ml_bpm))  # clamp to valid HR range

                # ── SECONDARY: FFT fallback (sanity check) ─────────────────
                amp_matrix = np.array(csi_data_read_parse._amp_buffer,
                                      dtype=np.float32)
                fft_bpm = fft_bpm_estimate(amp_matrix)
                fft_bpm = max(40.0, min(200.0, fft_bpm))

                # ── EMA smoothing ──────────────────────────────────────────
                if csi_data_read_parse._ml_ema is None:
                    csi_data_read_parse._ml_ema = ml_bpm
                else:
                    csi_data_read_parse._ml_ema = (
                        EMA_ALPHA * ml_bpm +
                        (1.0 - EMA_ALPHA) * csi_data_read_parse._ml_ema
                    )

                csi_data_read_parse._bpm_history.append(fft_bpm)
                csi_data_read_parse._bpm_history = \
                    csi_data_read_parse._bpm_history[-MEDIAN_WINDOW:]
                fft_median = float(np.median(csi_data_read_parse._bpm_history))
                if csi_data_read_parse._fft_ema is None:
                    csi_data_read_parse._fft_ema = fft_median
                else:
                    csi_data_read_parse._fft_ema = (
                        EMA_ALPHA * fft_median +
                        (1.0 - EMA_ALPHA) * csi_data_read_parse._fft_ema
                    )

                # ── Print result ───────────────────────────────────────────
                print("Heart Rate: {0:.1f} BPM  (CNN model | FFT ref: {1:.1f})".format(
                    csi_data_read_parse._ml_ema,
                    csi_data_read_parse._fft_ema))

        csi_data_complex[:-1] = csi_data_complex[1:]
        agc_gain_data[:-1] = agc_gain_data[1:]
        fft_gain_data[:-1] = fft_gain_data[1:]
        agc_gain_data[-1] = agc_gain
        fft_gain_data[-1] = fft_gain

        for i in range(csi_data_len // 2):
            csi_data_complex[-1][i] = complex(csi_raw_data[i * 2 + 1],
                                              csi_raw_data[i * 2])
    ser.close()
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Read CSI data from serial port and display it graphically")
    parser.add_argument('-p', '--port', dest='port', action='store', required=True,
                        help="Serial port number of csv_recv device")
    parser.add_argument('-s', '--store', dest='store_file', action='store', default='./csi_data.csv',
                        help="Save the data printed by the serial port to a file")
    parser.add_argument('-l', '--log', dest="log_file", action="store", default="./csi_data_log.txt",
                        help="Save other serial data the bad CSI data to a log file")

    args = parser.parse_args()
    serial_port = args.port
    file_name = args.store_file
    log_file_name = args.log_file

    csi_data_read_parse(serial_port, csv.writer(open(file_name, 'w')), open(log_file_name, 'w'))
