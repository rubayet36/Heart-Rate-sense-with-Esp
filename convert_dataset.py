import pandas as pd
import numpy as np

# 1. Configuration
PARQUET_FILE = '../synthetic_csi_data_1440min.parquet'
CSV_OUTPUT = 'training_labeled.csv'
WINDOW_SIZE = 100

print(f"Loading {PARQUET_FILE}...")
df = pd.read_parquet(PARQUET_FILE)

# 2. Extract only the columns we need (Heart Rate + 15 Amplitudes)
amp_cols = [f'amp_{i}' for i in range(15)]
df_subset = df[['heart_rate_bpm'] + amp_cols]

# 3. Calculate how many full windows of 100 packets we can make
n_samples = len(df_subset) // WINDOW_SIZE
print(f"Total packets: {len(df_subset)}. Converting to {n_samples} window samples...")

# Truncate dataset so it divides perfectly by 100
df_subset = df_subset.iloc[:n_samples * WINDOW_SIZE]

# 4. Reshape data
# Heart rates (we can just take the mean of the heart rate over the 100-packet window)
heart_rates = df_subset['heart_rate_bpm'].values.reshape(n_samples, WINDOW_SIZE).mean(axis=1)

# CSI Amplitudes (reshape into windows, then flatten each window)
amplitudes = df_subset[amp_cols].values.reshape(n_samples, WINDOW_SIZE * 15)

# 5. Combine into final array: [BPM, amp_flattened...]
final_data = np.column_stack((heart_rates, amplitudes))

# 6. Save to CSV
print(f"Saving to {CSV_OUTPUT}...")
# We use chunking to avoid massive memory usage while saving
pd.DataFrame(final_data).to_csv(CSV_OUTPUT, index=False, header=False)

print(f"Done! You can now run 'python train_from_collected.py'")
