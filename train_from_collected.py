#!/usr/bin/env python3
# train_from_collected.py
#
# Trains an LSTM on data collected by collect_training_data.py
# Uses raw CSI amplitudes (100 packets x N subcarriers) as input.
# This matches the Pulse-Fi paper's approach exactly.

import numpy as np
import os
import sys

print("Loading TensorFlow...")
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ── Settings ──────────────────────────────────────────────────────────────────
INPUT_FILE  = "training_labeled.csv"
OUTPUT_MODEL= "csi_hr_personal.keras"
WINDOW_SIZE = 100      # must match collect_training_data.py
EPOCHS      = 100
BATCH_SIZE  = 16

# ── Load data ─────────────────────────────────────────────────────────────────
print(f"\nLoading {INPUT_FILE} ...")
if not os.path.exists(INPUT_FILE):
    print(f"[ERROR] {INPUT_FILE} not found.")
    print("  Run collect_training_data.py first to collect samples.")
    sys.exit(1)

rows = []
with open(INPUT_FILE, 'r') as f:
    import csv
    reader = csv.reader(f)
    for row in reader:
        if len(row) < 2:
            continue
        try:
            rows.append([float(v) for v in row])
        except ValueError:
            continue

if len(rows) < 20:
    print(f"[ERROR] Only {len(rows)} samples found. Need at least 20.")
    print("  Collect more data first (aim for 200+ samples).")
    sys.exit(1)

data = np.array(rows)
labels = data[:, 0]           # first column = BPM
features = data[:, 1:]        # rest = flattened CSI amplitudes

print(f"  Loaded {len(labels)} samples")
print(f"  BPM range: {labels.min():.0f} - {labels.max():.0f}")
print(f"  Feature columns: {features.shape[1]}")

# Determine n_subcarriers from feature size
n_features = features.shape[1]
n_subcarriers = n_features // WINDOW_SIZE
if n_subcarriers == 0:
    n_subcarriers = 1
    print(f"[WARN] Unexpected feature size {n_features}, treating as 1D")
print(f"  Window: {WINDOW_SIZE} packets x {n_subcarriers} subcarriers")

# Reshape to (samples, WINDOW_SIZE, n_subcarriers)
# Pad or truncate each sample to exactly WINDOW_SIZE * n_subcarriers
target_len = WINDOW_SIZE * n_subcarriers
if features.shape[1] != target_len:
    print(f"[WARN] Feature length {features.shape[1]} != {target_len}, padding/trimming")
    if features.shape[1] < target_len:
        features = np.pad(features, ((0,0),(0, target_len - features.shape[1])))
    else:
        features = features[:, :target_len]

X = features.reshape(-1, WINDOW_SIZE, n_subcarriers).astype(np.float32)
y = labels.astype(np.float32)

# ── Normalize ─────────────────────────────────────────────────────────────────
# Normalize per-sample (each window independently)
X_flat = X.reshape(len(X), -1)
scaler = StandardScaler()
X_flat = scaler.fit_transform(X_flat)
X = X_flat.reshape(-1, WINDOW_SIZE, n_subcarriers)

# Save scaler for inference
np.save("personal_scaler.npy", np.array([scaler.mean_, scaler.scale_]))
print("  Scaler saved: personal_scaler.npy")

# ── Train/val split ───────────────────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"\n  Training samples: {len(X_train)}")
print(f"  Validation samples: {len(X_val)}")

# ── Build LSTM model ──────────────────────────────────────────────────────────
print("\nBuilding LSTM model...")
model = keras.Sequential([
    keras.layers.Input(shape=(WINDOW_SIZE, n_subcarriers)),
    keras.layers.LSTM(64, return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(32),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse',
              metrics=['mae'])
model.summary()

# ── Train ─────────────────────────────────────────────────────────────────────
print("\nTraining...")
callbacks = [
    keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True,
                                  monitor='val_mae'),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=7, verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
val_loss, val_mae = model.evaluate(X_val, y_val, verbose=0)
print(f"\nValidation MAE: {val_mae:.2f} BPM")
print(f"Validation RMSE: {np.sqrt(val_loss):.2f} BPM")

# ── Save ──────────────────────────────────────────────────────────────────────
model.save(OUTPUT_MODEL)
print(f"\nModel saved: {OUTPUT_MODEL}")

# Also convert to ONNX
try:
    import tf2onnx
    spec = (tf.TensorSpec(shape=[None, WINDOW_SIZE, n_subcarriers],
                          dtype=tf.float32, name="input"),)
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec,
                                                opset=13)
    import onnx
    onnx.save(onnx_model, "csi_hr_personal.onnx")
    print("ONNX model saved: csi_hr_personal.onnx")
    print("\nCopy these files to your Raspberry Pi:")
    print("  csi_hr_personal.onnx")
    print("  personal_scaler.npy")
    print("\nThen update read_and_process_csi.py to use the new model.")
except Exception as e:
    print(f"[INFO] ONNX export skipped ({e})")
    print("  Keras model saved. Convert to ONNX manually if needed.")

print("\nDone!")
