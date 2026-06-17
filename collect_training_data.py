#!/usr/bin/env python3
# collect_training_data.py
#
# Guided data collection script for CSI heart rate training.
# Uses your Samsung Fit 3 (or any band) as the reference BPM label.
#
# HOW IT WORKS:
#   - Reads CSI packets from the ESP32 via serial port
#   - Collects WINDOW_SIZE packets (= one training sample)
#   - After each window, asks you to read BPM from your band and type it in
#   - Saves everything to training_labeled.csv  (ready to train with)
#
# USAGE:
#   python3 collect_training_data.py -p /dev/ttyACM0
#   Aim for at least 200 labeled samples across different activities.

import sys
import os
import csv
import json
import argparse
import time
import numpy as np
import serial
from io import StringIO
import ast
from scipy.signal import butter, filtfilt, savgol_filter

# ── Settings ──────────────────────────────────────────────────────────────────
WINDOW_SIZE    = 100   # packets per training sample (must match train.py)
OUTPUT_FILE    = "training_labeled.csv"
SERIAL_BAUD    = 921600

DATA_COLUMNS_NAMES_C5C6 = [
    "type","id","mac","rssi","rate","noise_floor","fft_gain","agc_gain",
    "channel","local_timestamp","sig_len","rx_state","len","first_word","data"
]
DATA_COLUMNS_NAMES = [
    "type","id","mac","rssi","rate","sig_mode","mcs","bandwidth","smoothing",
    "not_sounding","aggregation","stbc","fec_coding","sgi","noise_floor",
    "ampdu_cnt","channel","secondary_channel","local_timestamp","ant",
    "sig_len","rx_state","len","first_word","data"
]

# ── Signal processing (same as inference script) ───────────────────────────────
def parse_csi_amplitudes(csi_str):
    values = ast.literal_eval(csi_str)
    pairs  = np.array(values).reshape(-1, 2)
    return np.abs(pairs[:, 1] + 1j * pairs[:, 0])

def remove_dc(signal, fs=20.0):
    nyq = fs / 2.0
    b, a = butter(3, [2.0 / nyq, 5.0 / nyq], btype='band')
    return filtfilt(b, a, signal)

def bandpass(signal, fs=20.0):
    nyq = fs / 2.0
    b, a = butter(3, [0.8 / nyq, 2.17 / nyq], btype='band')
    return filtfilt(b, a, signal)

def sg_smooth(x, wl=15, po=3):
    from scipy.signal import savgol_filter
    n = len(x)
    if n < wl:
        return x
    if wl % 2 == 0:
        wl += 1
    return savgol_filter(x, wl, po)

def process_packet(csi_str):
    amp   = parse_csi_amplitudes(csi_str)
    dc    = remove_dc(amp)
    bp    = bandpass(dc)
    shaped = sg_smooth(bp)
    return shaped

# ── Main collection loop ───────────────────────────────────────────────────────
def collect(port):
    # Prepare output CSV
    file_exists = os.path.exists(OUTPUT_FILE)
    out_f  = open(OUTPUT_FILE, 'a', newline='')
    writer = csv.writer(out_f)

    log_f  = open("collection_log.txt", 'a')

    ser = serial.Serial(port=port, baudrate=SERIAL_BAUD,
                        bytesize=8, parity='N', stopbits=1)
    if not ser.isOpen():
        print("[ERROR] Could not open serial port.")
        return

    print("\n" + "="*60)
    print("  CSI HEART RATE TRAINING DATA COLLECTOR")
    print("="*60)
    print(f"  Serial port : {port}")
    print(f"  Output file : {OUTPUT_FILE}")
    print(f"  Window size : {WINDOW_SIZE} packets per sample")
    print("="*60)
    print("\nINSTRUCTIONS:")
    print("  1. Sit still between the two ESP32 boards")
    print("  2. The script will collect", WINDOW_SIZE, "CSI packets per sample")
    print("  3. When prompted, glance at your Samsung Fit 3 and type the BPM")
    print("  4. Try to collect samples across different heart rates:")
    print("     - Resting (60-80 BPM): sit quietly for 5 min")
    print("     - Light (80-100 BPM):  walk in place for 2 min")
    print("     - Moderate (100-130): do jumping jacks for 1 min")
    print("  5. Aim for 200+ labeled samples total")
    print("\nPress ENTER to start collecting...")
    input()

    sample_count  = 0
    packet_buffer = []

    print("\n[INFO] Waiting for CSI data from ESP32...")

    while True:
        try:
            line = str(ser.readline())
        except KeyboardInterrupt:
            break

        line = line.lstrip("b'").rstrip("\\r\\n'")
        if 'CSI_DATA' not in line:
            log_f.write(line + '\n')
            continue

        reader   = csv.reader(StringIO(line))
        csi_data = next(reader)

        # Validate packet length
        try:
            csi_data_len = int(csi_data[-3])
        except (ValueError, IndexError):
            continue

        if len(csi_data) not in (len(DATA_COLUMNS_NAMES),
                                 len(DATA_COLUMNS_NAMES_C5C6)):
            continue

        try:
            csi_raw = json.loads(csi_data[-1])
        except json.JSONDecodeError:
            continue

        if csi_data_len != len(csi_raw):
            continue

        # Process the CSI packet
        try:
            shaped = process_packet(csi_data[24])
        except Exception:
            continue

        packet_buffer.append(shaped)

        # Progress indicator
        pct = int(len(packet_buffer) / WINDOW_SIZE * 20)
        bar = '#' * pct + '-' * (20 - pct)
        print(f"\r  Collecting [{bar}] {len(packet_buffer)}/{WINDOW_SIZE}",
              end='', flush=True)

        if len(packet_buffer) >= WINDOW_SIZE:
            # We have a full window — ask for BPM label
            print()  # newline after progress bar
            print("\n" + "-"*50)
            print(f"  Sample #{sample_count + 1} ready!")
            print("  Look at your Samsung Fit 3 right now.")

            bpm = None
            while bpm is None:
                try:
                    raw = input("  Enter the BPM shown on your band (or 's' to skip): ").strip()
                    if raw.lower() == 's':
                        print("  [SKIP] Sample discarded.")
                        packet_buffer = []
                        break
                    bpm = float(raw)
                    if not (30 <= bpm <= 220):
                        print("  [WARN] BPM must be between 30-220, try again.")
                        bpm = None
                except ValueError:
                    print("  [WARN] Enter a number (e.g. 75)")

            if bpm is None:
                continue

            # Flatten the window and write one row: [bpm, f1, f2, ..., fN]
            # Each row = 1 BPM label + WINDOW_SIZE * n_subcarriers amplitude values
            flat_window = []
            for pkt in packet_buffer:
                flat_window.extend(pkt.tolist())

            writer.writerow([bpm] + flat_window)
            out_f.flush()

            sample_count += 1
            ts = time.strftime("%H:%M:%S")
            print(f"  [SAVED] Sample #{sample_count}  BPM={bpm:.0f}  time={ts}")
            print(f"  Total samples so far: {sample_count}")
            print("-"*50)

            if sample_count % 20 == 0:
                print(f"\n*** {sample_count} samples collected! ***")
                print("  Take a break or change activity, then press ENTER to continue...")
                input()

            packet_buffer = []

    ser.close()
    out_f.close()
    log_f.close()
    print(f"\n[DONE] Collected {sample_count} samples saved to {OUTPUT_FILE}")
    print(f"       Now run:  python3 train_from_collected.py")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Collect labeled CSI training data using your smartband as reference")
    parser.add_argument('-p', '--port', required=True,
                        help="Serial port (e.g. /dev/ttyACM0)")
    args = parser.parse_args()
    collect(args.port)
