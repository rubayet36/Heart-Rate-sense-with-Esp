#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_from_csv.py
=================
Trains an LSTM heart-rate regression model from the pre-processed
WiFi-CSI-MiningTool HeartRateDataset.csv (81 features + 1 BPM label).

Dataset source:
  WiFi-CSI-MiningTool-main/Datasets/WithFeatures/HeartRateDataset.csv

Output:
  csi_hr.keras  — drop-in replacement for the model used by read_and_process_csi.py

Usage:
  python train_from_csv.py
  python train_from_csv.py --csv path/to/HeartRateDataset.csv
  python train_from_csv.py --epochs 200 --batch 64 --window 30
"""

import argparse
import os
import datetime
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─── Default paths ────────────────────────────────────────────────────────────
DEFAULT_CSV = os.path.join(
    os.path.dirname(__file__),
    "..",
    "WiFi-CSI-MiningTool-main",
    "Datasets",
    "WithFeatures",
    "HeartRateDataset.csv",
)

OUTPUT_MODEL = os.path.join(os.path.dirname(__file__), "csi_hr.keras")

# ─── Hyper-parameters ─────────────────────────────────────────────────────────
WINDOW_SIZE   = 30      # number of consecutive feature-rows per LSTM sequence
MSE_THRESHOLD = 10.0   # early-stop when val_loss drops below this BPM² value
EPOCHS        = 300
BATCH_SIZE    = 32
LEARNING_RATE = 0.001
VAL_SPLIT     = 0.2
TEST_SPLIT    = 0.1


# ─── Early-stop callback ──────────────────────────────────────────────────────
class ThresholdStop(keras.callbacks.Callback):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        val_loss = (logs or {}).get("val_loss", float("inf"))
        if val_loss <= self.threshold or os.path.isfile("training.stop"):
            print(f"\nEarly stop at epoch {epoch+1}: val_loss={val_loss:.4f} <= {self.threshold}")
            self.model.stop_training = True


# ─── Data loading ─────────────────────────────────────────────────────────────
def load_dataset(csv_path: str):
    print(f"Loading dataset: {csv_path}")
    data = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    print(f"  Raw shape : {data.shape}")

    X_raw = data[:, :-1]   # 81 pre-extracted features
    y_raw = data[:, -1]    # BPM labels (51-100)

    print(f"  Features  : {X_raw.shape[1]} columns")
    print(f"  BPM range : {y_raw.min():.1f} - {y_raw.max():.1f}")
    return X_raw, y_raw


# ─── Sliding-window builder ───────────────────────────────────────────────────
def build_windows(X: np.ndarray, y: np.ndarray, window: int):
    """
    Convert a (N, F) feature matrix into overlapping windows of shape
    (N-window, window, F) with a scalar BPM label per window (mean of window).
    """
    X_wins, y_wins = [], []
    for i in range(len(X) - window):
        X_wins.append(X[i : i + window])
        y_wins.append(y[i : i + window].mean())
    return np.array(X_wins, dtype=np.float32), np.array(y_wins, dtype=np.float32)


# ─── Model definition ─────────────────────────────────────────────────────────
def build_model(window: int, n_features: int) -> keras.Model:
    inp = keras.Input(shape=(window, n_features), name="csi_features")

    x = keras.layers.LSTM(128, return_sequences=True, name="lstm_1")(inp)
    x = keras.layers.Dropout(0.2, name="drop_1")(x)
    x = keras.layers.LSTM(64, return_sequences=True, name="lstm_2")(x)
    x = keras.layers.Dropout(0.2, name="drop_2")(x)
    x = keras.layers.LSTM(32, name="lstm_3")(x)
    x = keras.layers.Dropout(0.2, name="drop_3")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_1")(x)
    x = keras.layers.Dense(16, activation="relu", name="dense_2")(x)
    out = keras.layers.Dense(1, name="hr_output")(x)

    model = keras.Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"],
    )
    return model


# ─── Main ─────────────────────────────────────────────────────────────────────
def main(args):
    # 1. Load
    X_raw, y_raw = load_dataset(args.csv)

    # 2. Normalise features (StandardScaler fitted on train split only)
    scaler = StandardScaler()

    # Quick split to fit scaler on train portion only
    split_idx = int(len(X_raw) * (1 - args.val_split - args.test_split))
    X_train_raw = X_raw[:split_idx]
    scaler.fit(X_train_raw)
    X_scaled = scaler.transform(X_raw).astype(np.float32)

    # Save scaler for optional use during inference
    scaler_path = os.path.join(os.path.dirname(args.output), "feature_scaler.npy")
    np.save(scaler_path, np.vstack([scaler.mean_, scaler.scale_]))
    print(f"  Scaler saved -> {scaler_path}")

    # 3. Build sliding windows
    X_wins, y_wins = build_windows(X_scaled, y_raw, args.window)
    print(f"  Window shape : {X_wins.shape}  (samples, window, features)")
    print(f"  Label shape  : {y_wins.shape}")

    # 4. Train / val / test split (time-ordered, no shuffle to avoid leakage)
    n = len(X_wins)
    n_test = int(n * args.test_split)
    n_val  = int(n * args.val_split)

    X_test, y_test       = X_wins[-n_test:], y_wins[-n_test:]
    X_val,  y_val        = X_wins[-(n_test + n_val):-n_test], y_wins[-(n_test + n_val):-n_test]
    X_train, y_train     = X_wins[:-(n_test + n_val)], y_wins[:-(n_test + n_val)]

    print(f"\n  Train : {X_train.shape[0]} samples")
    print(f"  Val   : {X_val.shape[0]} samples")
    print(f"  Test  : {X_test.shape[0]} samples")

    # 5. Build model
    n_features = X_wins.shape[2]
    model = build_model(args.window, n_features)
    model.summary()

    callbacks = [
        ThresholdStop(threshold=args.mse_threshold),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=30, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=args.output, monitor="val_loss",
            save_best_only=True, verbose=1
        ),
    ]

    # 7. Train
    print(f"\nTraining started at {datetime.datetime.now().strftime('%H:%M:%S')} ...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=callbacks,
        verbose=2,
    )

    # 8. Evaluate on held-out test set
    print("\n--- Test-set evaluation ---")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test MSE : {test_loss:.4f} BPM^2")
    print(f"  Test MAE : {test_mae:.4f} BPM")
    print(f"  Test RMSE: {test_loss**0.5:.4f} BPM")

    # 9. Save final model (best weights already restored by EarlyStopping)
    model.save(args.output)
    print(f"\nModel saved -> {args.output}")
    print("Done! You can now run read_and_process_csi.py with this model.")


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train LSTM heart-rate model from WiFi-CSI-MiningTool CSV"
    )
    parser.add_argument(
        "--csv", default=DEFAULT_CSV,
        help="Path to HeartRateDataset.csv  (default: auto-detected relative path)"
    )
    parser.add_argument(
        "--output", default=OUTPUT_MODEL,
        help="Output model path  (default: csi_hr.keras)"
    )
    parser.add_argument("--window",       type=int,   default=WINDOW_SIZE,   help="LSTM sequence length (default: 30)")
    parser.add_argument("--epochs",       type=int,   default=EPOCHS,        help="Max training epochs  (default: 300)")
    parser.add_argument("--batch",        type=int,   default=BATCH_SIZE,    help="Batch size           (default: 32)")
    parser.add_argument("--lr",           type=float, default=LEARNING_RATE, help="Learning rate        (default: 0.001)")
    parser.add_argument("--mse-threshold",type=float, default=MSE_THRESHOLD, help="Early-stop MSE goal  (default: 10.0)")
    parser.add_argument("--val-split",    type=float, default=VAL_SPLIT,     help="Validation fraction  (default: 0.2)")
    parser.add_argument("--test-split",   type=float, default=TEST_SPLIT,    help="Test fraction        (default: 0.1)")

    args = parser.parse_args()
    main(args)
