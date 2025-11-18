import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
# Load your walking and turning data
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


# Function to extract features
def extract_features(freqs, mag):
    # Find the dominant frequency (peak in the magnitude spectrum)
    dominant_freq = freqs[np.argmax(mag)]

    # Peak amplitude (magnitude at dominant frequency)
    peak_amplitude = np.max(mag)

    # Frequency bands (example: low frequencies up to 1 Hz and high frequencies above 1 Hz)
    low_freq_band = mag[freqs <= 1].sum()  # Sum of magnitudes below 1 Hz
    high_freq_band = mag[freqs > 1].sum()  # Sum of magnitudes above 1 Hz

    return dominant_freq, peak_amplitude, low_freq_band, high_freq_band


# Extract features for walking and turning (on each axis)
walking_features_x = extract_features(walking_x_freq, walking_x_mag)
walking_features_y = extract_features(walking_y_freq, walking_y_mag)
walking_features_z = extract_features(walking_z_freq, walking_z_mag)

turning_features_x = extract_features(turning_x_freq, turning_x_mag)
turning_features_y = extract_features(turning_y_freq, turning_y_mag)
turning_features_z = extract_features(turning_z_freq, turning_z_mag)

# Create lists to hold the features for easy plotting
walking_dominant_freq = [walking_features_x[0], walking_features_y[0], walking_features_z[0]]
turning_dominant_freq = [turning_features_x[0], turning_features_y[0], turning_features_z[0]]

walking_peak_amplitude = [walking_features_x[1], walking_features_y[1], walking_features_z[1]]
turning_peak_amplitude = [turning_features_x[1], turning_features_y[1], turning_features_z[1]]

walking_low_freq_band = [walking_features_x[2], walking_features_y[2], walking_features_z[2]]
turning_low_freq_band = [turning_features_x[2], turning_features_y[2], turning_features_z[2]]

walking_high_freq_band = [walking_features_x[3], walking_features_y[3], walking_features_z[3]]
turning_high_freq_band = [turning_features_x[3], turning_features_y[3], turning_features_z[3]]

# Plotting: Feature Distribution (Histogram/Box Plot)

# Create a comparison plot for the dominant frequency
plt.figure(figsize=(15, 5))
plt.subplot(1, 2, 1)
plt.boxplot([walking_dominant_freq, turning_dominant_freq], labels=['Walking', 'Turning'])
plt.title('Feature Distribution: Dominant Frequency')
plt.ylabel('Frequency (Hz)')

# Plotting peak amplitude
plt.subplot(1, 2, 2)
plt.boxplot([walking_peak_amplitude, turning_peak_amplitude], labels=['Walking', 'Turning'])
plt.title('Feature Distribution: Peak Amplitude')
plt.ylabel('Amplitude')

plt.tight_layout()
plt.show()

# Optionally, you can also use histograms
plt.figure(figsize=(15, 5))

# Histogram for Dominant Frequency
plt.subplot(1, 2, 1)
plt.hist(walking_dominant_freq, alpha=0.7, label='Walking', bins=10)
plt.hist(turning_dominant_freq, alpha=0.7, label='Turning', bins=10)
plt.title('Feature Distribution: Dominant Frequency')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Count')
plt.legend()

# Histogram for Peak Amplitude
plt.subplot(1, 2, 2)
plt.hist(walking_peak_amplitude, alpha=0.7, label='Walking', bins=10)
plt.hist(turning_peak_amplitude, alpha=0.7, label='Turning', bins=10)
plt.title('Feature Distribution: Peak Amplitude')
plt.xlabel('Amplitude')
plt.ylabel('Count')
plt.legend()

plt.tight_layout()
plt.show()