import pandas as pd
from scipy.stats import zscore
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

# Calling the file from the directory
df_original = pd.read_excel(r"C:\Users\nbeki\Downloads\Gyroscope_Turning.xlsx")

# Columns to clean
CC = ['x', 'y', 'z']
SD = 5

# Clean data using Z-score
df_cleaned = df_original.copy()
for col in CC:
    df_cleaned = df_cleaned[(abs(zscore(df_cleaned[col])) < SD)]
df_cleaned.to_excel(r"cleaned_Gyro_data_Turning.xlsx", index=False)

# Calculate Range Amplitude per axis just to make sense of things better
print("Range Amplitude per axis (after cleaning):")
for col in CC:
    amp = df_cleaned[col].max() - df_cleaned[col].min()
    print(f"{col}: {amp:.3f}")

# Plot x, y, z vs time before and after cleaning
t_c = 'time'

plt.figure(figsize=(15, 10))
colors = {'x':'r', 'y':'g', 'z':'b'}

for i, col in enumerate(CC):
    plt.subplot(len(CC), 1, i+1)
    plt.plot(df_original[t_c], df_original[col], label='Original', alpha=0.6)
    plt.plot(df_cleaned[t_c], df_cleaned[col], label='Cleaned', alpha=0.9)
    plt.title(f'{col} vs {t_c}')
    plt.xlabel('Time')
    plt.ylabel(col)
    plt.legend()

plt.tight_layout(pad=2.0)
plt.show()
#
#Calculating sample frequencies

# Load your cleaned data
df = pd.read_excel(r"C:\Users\nbeki\PycharmProjects\pythonProject6\cleaned_Gyro_data_Turning.xlsx")

t_c = 'time'  # replace with your actual column name

# Convert the column to pandas datetime if not already
df[t_c] = pd.to_datetime(df[t_c])

# Calculate time difference in seconds
time_diff = df[t_c].diff().dt.total_seconds().dropna()

# Average time difference
mean_dt = time_diff.mean()

# Sampling frequency in Hz
fs = 1 / mean_dt

print(f"Average time between samples: {mean_dt:.6f} seconds")
print(f"Estimated sampling frequency: {fs:.2f} Hz")


#Filtering Using Low-Pass filter

# Call cleaned data from the directory
df_cleaned = pd.read_excel(r"C:\Users\nbeki\PycharmProjects\pythonProject6\cleaned_Gyro_data_Turning.xlsx")
CC = ['x', 'y', 'z']
t_c = 'time'
fs = 55.2  # sampling frequency in Hz calculated from the average time between samples
cutoff = 2  # low-pass cutoff frequency


# Ensuring time is in seconds
# Compute expected delta between samples
e_dt = 1 / fs

# Compute actual median delta in time column
a_dt = df_cleaned[t_c].diff().median()

# If the time column isn't close to expected, rebuild it in seconds
if not np.isclose(a_dt, e_dt, rtol=0.1):
    print("⚠ Time column does not match expected sampling rate. Reconstructing time in seconds.")
    df_cleaned[t_c] = np.arange(len(df_cleaned)) * e_dt
else:
    print("✅ Time column already appears to be in seconds.")

# Define low-pass filter
def butter_lowpass(cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def lowpass_filter(data, cutoff, fs, order=4):
    b, a = butter_lowpass(cutoff, fs, order=order)
    return filtfilt(b, a, data)


# Apply low-pass filter
df_filtered_actual = df_cleaned.copy()
for col in CC:
    df_filtered_actual[f'{col}_lowpass'] = lowpass_filter(df_cleaned[col], cutoff, fs)

# Save the filtered data to a new Excel file after filtering
df_filtered_actual.to_excel(r"filtered_Gyro_data_Turning_Final.xlsx", index=False)

# Adjustable zoom window parameters
start_time = 10.0  # Start time in seconds for zoom
end_time = 13.0    # End time in seconds for zoom

# Convert start and end time to indices
start_idx = np.searchsorted(df_cleaned[t_c], start_time)
end_idx = np.searchsorted(df_cleaned[t_c], end_time)

# Ensure indices are within bounds
start_idx = max(start_idx, 0)
end_idx = min(end_idx, len(df_cleaned))


# Plotting
plt.figure(figsize=(15, 12))
colors = {'x': 'r', 'y': 'g', 'z': 'k'}

for i, col in enumerate(CC):
    plt.subplot(len(CC), 1, i + 1)

    # Original
    plt.plot(df_original[t_c][start_idx:end_idx],
             df_original[col][start_idx:end_idx],
             label='Original', alpha=0.6, color=colors[col])

    # Difference (Original - Filtered)
    plt.plot(df_original[t_c][start_idx:end_idx],
             df_original[col][start_idx:end_idx] - df_filtered_actual[f'{col}_lowpass'][start_idx:end_idx],
             label='Original - Filtered', alpha=0.8, linestyle='-')

    plt.title(f'{col} vs {t_c} (Zoomed on time {start_time}s to {end_time}s)')
    plt.xlabel('Time (s)')
    plt.ylabel(col)
    plt.legend()

plt.tight_layout(pad=3.0)
plt.show()
