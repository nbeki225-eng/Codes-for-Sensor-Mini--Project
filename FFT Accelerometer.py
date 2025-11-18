import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# Load the walking and turning data
df_walking = pd.read_excel(r"C:\Users\nbeki\PycharmProjects\pythonProject6\filtered_data_Accelerometer_Walking.xlsx")  # Update with correct path
df_turning = pd.read_excel(r"C:\Users\nbeki\PycharmProjects\pythonProject6\filtered_data_Turning_Accelerometer.xlsx")  # Update with correct path

# Define function to calculate FFT
def compute_fft(df, axis):
    # Sample rate (Assuming it's consistent between walking and turning)
    fs = 55.2  # Sampling frequency in Hz (adjust as needed)

    # Apply FFT to each column
    N = len(df)  # Number of samples
    T = 1.0 / fs  # Sample spacing
    x = df['time']  # Time values (if needed, can be normalized)

    # Perform FFT on the selected axis ('x', 'y', or 'z')
    y = df[axis].values  # Get the data for that axis

    # Apply FFT
    fft_values = np.fft.fft(y)
    fft_freqs = np.fft.fftfreq(N, T)

    # Take the absolute value of the FFT result (magnitude)
    fft_magnitude = np.abs(fft_values)

    # Only take the positive frequencies (real, physical values)
    positive_freqs = fft_freqs[:N // 2]
    positive_magnitude = fft_magnitude[:N // 2]

    return positive_freqs, positive_magnitude

# Compute FFT for walking and turning conditions (for each axis)
walking_x_freq, walking_x_mag = compute_fft(df_walking, 'x')
walking_y_freq, walking_y_mag = compute_fft(df_walking, 'y')
walking_z_freq, walking_z_mag = compute_fft(df_walking, 'z')

turning_x_freq, turning_x_mag = compute_fft(df_turning, 'x')
turning_y_freq, turning_y_mag = compute_fft(df_turning, 'y')
turning_z_freq, turning_z_mag = compute_fft(df_turning, 'z')

# Function to highlight the peak frequency on the plot
def plot_fft_with_peak(freqs, mag, label, ax):
    # Find the dominant frequency (peak in the magnitude spectrum)
    peak_idx = np.argmax(mag)
    peak_freq = freqs[peak_idx]
    peak_mag = mag[peak_idx]

    # Plot the FFT
    ax.plot(freqs, mag, label=label, alpha=0.7)

    # Highlight the peak frequency
    ax.axvline(x=peak_freq, color='r', linestyle='--', label=f'Peak Frequency: {peak_freq:.2f} Hz')
    ax.scatter(peak_freq, peak_mag, color='r')  # Mark the peak with a red dot

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude')
    ax.legend()

# Plotting FFT results and highlight peak frequencies (Walking vs Turning)
fig, axes = plt.subplots(3, 1, figsize=(15, 12))

# Plot each axis (x, y, z)
for i, col in enumerate(['x', 'y', 'z']):
    ax = axes[i]

    # Plot FFT for Walking and Turning on the same graph for comparison
    plot_fft_with_peak(walking_x_freq, walking_x_mag if col == 'x' else walking_y_mag if col == 'y' else walking_z_mag,
                       label=f'Walking - {col} axis', ax=ax)
    plot_fft_with_peak(turning_x_freq, turning_x_mag if col == 'x' else turning_y_mag if col == 'y' else turning_z_mag,
                       label=f'Turning - {col} axis', ax=ax)

    ax.set_title(f'Comparative FFT of Accelerometer - {col} Axis (Walking vs Turning)')

plt.tight_layout(pad=3.0)
plt.show()
