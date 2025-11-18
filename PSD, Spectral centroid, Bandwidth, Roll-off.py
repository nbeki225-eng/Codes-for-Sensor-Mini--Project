import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

# Function to compute PSD using Welch's method
def compute_psd(df, axis, fs=55.2, nperseg=1024):
    # Get the data for the specified axis
    y = df[axis].values

    # Compute the Power Spectral Density (PSD)
    f, Pxx = welch(y, fs=fs, nperseg=nperseg)
    return f, Pxx

# Function to compute Spectral Centroid
def spectral_centroid(frequencies, psd):
    return np.sum(frequencies * psd) / np.sum(psd)

# Function to compute Bandwidth (standard deviation of frequency)
def spectral_bandwidth(frequencies, psd, centroid):
    return np.sqrt(np.sum((frequencies - centroid) ** 2 * psd) / np.sum(psd))

# Function to compute Spectral Roll-off
def spectral_rolloff(frequencies, psd, threshold=0.85):
    cumulative_sum = np.cumsum(psd) / np.sum(psd)
    rolloff_index = np.where(cumulative_sum >= threshold)[0][0]
    return frequencies[rolloff_index]

# Load your data
df_walking = pd.read_excel(r"C:\Users\nbeki\PycharmProjects\pythonProject6\filtered_data_gyro_walking_Final.xlsx")
df_turning = pd.read_excel(r"C:\Users\nbeki\PycharmProjects\pythonProject6\filtered_Gyro_data_Turning_Final.xlsx")

# Define the axis you want to compute for, for example 'x', 'y', or 'z'
axis = 'x'

# Compute PSD for both Walking and Turning (you can loop through each axis as needed)
fs = 55.2  # Sampling frequency in Hz
f_walking, Pxx_walking = compute_psd(df_walking, axis, fs)
f_turning, Pxx_turning = compute_psd(df_turning, axis, fs)

# Calculate Spectral Features (Centroid, Bandwidth, Roll-off) for Walking and Turning
centroid_walking = spectral_centroid(f_walking, Pxx_walking)
bandwidth_walking = spectral_bandwidth(f_walking, Pxx_walking, centroid_walking)
rolloff_walking = spectral_rolloff(f_walking, Pxx_walking)

centroid_turning = spectral_centroid(f_turning, Pxx_turning)
bandwidth_turning = spectral_bandwidth(f_turning, Pxx_turning, centroid_turning)
rolloff_turning = spectral_rolloff(f_turning, Pxx_turning)

# Print out the results
print("Walking (Spectral Features):")
print(f"Centroid: {centroid_walking:.2f} Hz")
print(f"Bandwidth: {bandwidth_walking:.2f} Hz")
print(f"Roll-off: {rolloff_walking:.2f} Hz")

print("\nTurning (Spectral Features):")
print(f"Centroid: {centroid_turning:.2f} Hz")
print(f"Bandwidth: {bandwidth_turning:.2f} Hz")
print(f"Roll-off: {rolloff_turning:.2f} Hz")

# Plotting the PSD for both Walking and Turning for comparison
plt.figure(figsize=(15, 10))

# Plot PSD for Walking
plt.subplot(2, 1, 1)
plt.plot(f_walking, Pxx_walking, label="Walking", color='blue')
plt.axvline(x=centroid_walking, color='red', linestyle='--', label=f'Centroid: {centroid_walking:.2f} Hz')
plt.axvline(x=rolloff_walking, color='green', linestyle='--', label=f'Roll-off: {rolloff_walking:.2f} Hz')
plt.title("Power Spectral Density (Walking)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power/Frequency (dB/Hz)")
plt.legend()

# Plot PSD for Turning
plt.subplot(2, 1, 2)
plt.plot(f_turning, Pxx_turning, label="Turning", color='orange')
plt.axvline(x=centroid_turning, color='red', linestyle='--', label=f'Centroid: {centroid_turning:.2f} Hz')
plt.axvline(x=rolloff_turning, color='green', linestyle='--', label=f'Roll-off: {rolloff_turning:.2f} Hz')
plt.title("Power Spectral Density (Turning)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power/Frequency (dB/Hz)")
plt.legend()

plt.tight_layout()
plt.show()
