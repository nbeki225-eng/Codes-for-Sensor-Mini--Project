import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch

# Load your walking accelerometer data
df_walking = pd.read_excel(r"C:\Users\nbeki\OneDrive\Desktop\Accelerometer.xlsx")  # Update with correct path

# Define the time column and accelerometer axes
t_c = 'time'  # Time column name
CC = ['x', 'y', 'z']  # Columns for accelerometer axes (x, y, z)

# Plotting Raw Accelerometer Data (Walking)
plt.figure(figsize=(15, 6))
for i, col in enumerate(CC):
    plt.subplot(len(CC), 1, i + 1)
    plt.plot(df_walking[t_c], df_walking[col], label=f'Raw {col} Data', alpha=0.6)
    plt.title(f'Raw {col} Accelerometer Data (Walking)')
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration (m/s²)')
    plt.legend()
plt.tight_layout(pad=3.0)
plt.show()


def butter_lowpass(cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def lowpass_filter(data, cutoff, fs, order=4):
    b, a = butter_lowpass(cutoff, fs, order)
    return filtfilt(b, a, data)

# Sampling frequency and cutoff frequency
fs = 55.2  # Example: adjust based on your actual data sampling rate
cutoff = 3  # Low-pass filter cutoff frequency in Hz

# Apply low-pass filter to each axis of the accelerometer data
df_filtered = df_walking.copy()
for col in CC:
    df_filtered[f'{col}_filtered'] = lowpass_filter(df_walking[col], cutoff, fs)

# Plotting Raw vs Filtered Data
plt.figure(figsize=(15, 6))
for i, col in enumerate(CC):
    plt.subplot(len(CC), 1, i + 1)
    plt.plot(df_walking[t_c], df_walking[col], label=f'Raw {col} Data', alpha=0.6)
    plt.plot(df_filtered[t_c], df_filtered[f'{col}_filtered'], label=f'Filtered {col} Data', alpha=0.9)
    plt.title(f'Raw vs Filtered {col} Accelerometer Data (Walking)')
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration (m/s²)')
    plt.legend()
plt.tight_layout(pad=3.0)
plt.show()

# Function to compute PSD using Welch's method
def compute_psd(df, axis, fs=55.2, nperseg=1024):
    y = df[axis].values
    f, Pxx = welch(y, fs=fs, nperseg=nperseg)
    return f, Pxx

# Compute PSD for the filtered accelerometer data (e.g., x-axis)
f_filtered, Pxx_filtered_x = compute_psd(df_filtered, 'x', fs)
f_filtered, Pxx_filtered_y = compute_psd(df_filtered, 'y', fs)
f_filtered, Pxx_filtered_z = compute_psd(df_filtered, 'z', fs)

# Function to compute Spectral Centroid
def spectral_centroid(frequencies, psd):
    return np.sum(frequencies * psd) / np.sum(psd)

# Function to compute Bandwidth
def spectral_bandwidth(frequencies, psd, centroid):
    return np.sqrt(np.sum((frequencies - centroid) ** 2 * psd) / np.sum(psd))

# Function to compute Spectral Roll-off
def spectral_rolloff(frequencies, psd, threshold=0.85):
    cumulative_sum = np.cumsum(psd) / np.sum(psd)
    rolloff_index = np.where(cumulative_sum >= threshold)[0][0]
    return frequencies[rolloff_index]

# Calculate features for filtered data (example: x-axis)
centroid_x = spectral_centroid(f_filtered, Pxx_filtered_x)
bandwidth_x = spectral_bandwidth(f_filtered, Pxx_filtered_x, centroid_x)
rolloff_x = spectral_rolloff(f_filtered, Pxx_filtered_x)

centroid_y = spectral_centroid(f_filtered, Pxx_filtered_y)
bandwidth_y = spectral_bandwidth(f_filtered, Pxx_filtered_y, centroid_y)
rolloff_y = spectral_rolloff(f_filtered, Pxx_filtered_y)

centroid_z = spectral_centroid(f_filtered, Pxx_filtered_z)
bandwidth_z = spectral_bandwidth(f_filtered, Pxx_filtered_z, centroid_z)
rolloff_z = spectral_rolloff(f_filtered, Pxx_filtered_z)

# Print extracted spectral features
print("Spectral Features for x-axis (Walking):")
print(f"Centroid: {centroid_x:.2f} Hz")
print(f"Bandwidth: {bandwidth_x:.2f} Hz")
print(f"Roll-off: {rolloff_x:.2f} Hz")

print("\nSpectral Features for y-axis (Walking):")
print(f"Centroid: {centroid_y:.2f} Hz")
print(f"Bandwidth: {bandwidth_y:.2f} Hz")
print(f"Roll-off: {rolloff_y:.2f} Hz")

print("\nSpectral Features for z-axis (Walking):")
print(f"Centroid: {centroid_z:.2f} Hz")
print(f"Bandwidth: {bandwidth_z:.2f} Hz")
print(f"Roll-off: {rolloff_z:.2f} Hz")

# Plotting PSD for x, y, z with Centroid and Roll-off markers
plt.figure(figsize=(15, 10))

# Plot PSD for Walking
plt.subplot(3, 1, 1)
plt.plot(f_filtered, Pxx_filtered_x, label="Filtered x Data")
plt.axvline(x=centroid_x, color='red', linestyle='--', label=f'Centroid: {centroid_x:.2f} Hz')
plt.axvline(x=rolloff_x, color='green', linestyle='--', label=f'Roll-off: {rolloff_x:.2f} Hz')
plt.title("Power Spectral Density (Filtered x - Walking)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power/Frequency (dB/Hz)")
plt.legend()

plt.subplot(3, 1, 2)
plt.plot(f_filtered, Pxx_filtered_y, label="Filtered y Data")
plt.axvline(x=centroid_y, color='red', linestyle='--', label=f'Centroid: {centroid_y:.2f} Hz')
plt.axvline(x=rolloff_y, color='green', linestyle='--', label=f'Roll-off: {rolloff_y:.2f} Hz')
plt.title("Power Spectral Density (Filtered y - Walking)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power/Frequency (dB/Hz)")
plt.legend()

plt.subplot(3, 1, 3)
plt.plot(f_filtered, Pxx_filtered_z, label="Filtered z Data")
plt.axvline(x=centroid_z, color='red', linestyle='--', label=f'Centroid: {centroid_z:.2f} Hz')
plt.axvline(x=rolloff_z, color='green', linestyle='--', label=f'Roll-off: {rolloff_z:.2f} Hz')
plt.title("Power Spectral Density (Filtered z - Walking)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power/Frequency (dB/Hz)")
plt.legend()

plt.tight_layout(pad=3.0)
plt.show()
