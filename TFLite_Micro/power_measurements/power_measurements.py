import pandas as pd

# === CONFIG ===
VOLTAGE_V = 3.3  # ESP32 supply voltage
CSV_PATH = "esp32_240MHz_power_log.csv"  
BASELINE_WINDOW_MS = 10000  # last 10 seconds

# === LOAD CSV ===
df = pd.read_csv(CSV_PATH, sep=r'[\s,;]+', engine='python')

# Ensure correct column names
required_cols = ['Timestamp(ms)', 'Current(uA)', 'D0']
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")


# === DETECT INFERENCE REGION (D0 HIGH) ===
timestamps = df['Timestamp(ms)'].values

# Find rising and falling edges of D0
start_indices = df.index[(df['D0'].shift(1, fill_value=0) == 0) & (df['D0'] == 1)].tolist()
end_indices = df.index[(df['D0'].shift(1, fill_value=0) == 1) & (df['D0'] == 0)].tolist()

if not start_indices or not end_indices:
    raise ValueError("No inference start/end detected (D0 signal never goes high/low).")

# If multiple inferences, take the first one
start_idx = start_indices[0]
end_idx = next((i for i in end_indices if i > start_idx), None)
if end_idx is None:
    raise ValueError("No matching falling edge found for inference start.")

# === INFERENCE DURATION ===
t_start = timestamps[start_idx]
t_end = timestamps[end_idx]
inference_duration_ms = t_end - t_start

# === POWER CALCULATIONS ===
# Convert current to A, compute instantaneous power
df['Power(W)'] = (df['Current(uA)'] / 1e6) * VOLTAGE_V

# Inference average power
inference_power_avg_mW = df.loc[start_idx:end_idx, 'Power(W)'].mean() * 1000  # mW

# Baseline average power (last 10 000 ms)
t_max = df['Timestamp(ms)'].max()
baseline_start_time = t_max - BASELINE_WINDOW_MS
baseline_df = df[df['Timestamp(ms)'] >= baseline_start_time]
baseline_power_avg_mW = baseline_df['Power(W)'].mean() * 1000

# === RESULTS ===
print("=== ESP32 Inference Power Analysis ===")
print(f"Inference start: {t_start:.3f} ms")
print(f"Inference end:   {t_end:.3f} ms")
print(f"Inference duration: {inference_duration_ms:.3f} ms")
print(f"Average inference power: {inference_power_avg_mW:.3f} mW")
print(f"Baseline (last 10 s) power: {baseline_power_avg_mW:.3f} mW")
print(f"IC average inference power: {(inference_power_avg_mW-baseline_power_avg_mW):.3f} mW")
