import warnings
from typing import Tuple

import numpy as np
import jax.numpy as jnp
from scipy.signal import find_peaks

import matplotlib.pyplot as plt


def get_autocorrelation_period(signal: jnp.ndarray, sampling_frequency: float):
    """
    Calculate the period of the oscillation within the `signal` using autocorrelation.
    Retrieved from https://stackoverflow.com/questions/59265603/how-to-find-period-of-signal-autocorrelation-vs-fast-
                    fourier-transform-vs-power/59267175#59267175

    Compatible with jax.

    Args:
        signal (jnp.ndarray): The time series of the signal.
        sampling_frequency (float): The sampling frequency of the signal.

    Returns:
        float: the period (hours/cycle) of oscillation within the signal.
    """
    try:
        acf = jnp.correlate(signal, signal, 'full')[-len(signal):]
        inflection = jnp.diff(jnp.sign(jnp.diff(acf)))
        peaks = (inflection < 0).nonzero()[0] + 1
        delay = peaks[acf[peaks].argmax()]  # Signal frequency = (1/delay) * sampling frequency
        signal_frequency = sampling_frequency / delay  # cycles per second
        period = 1 / (signal_frequency * 60 * 60)  # Period of the cycle (hours)
        return period

    except ValueError:
        return 0


def get_FFT_period(signal: jnp.ndarray, sampling_frequency: float):
    """
    Calculate the period of the oscillation within the `signal` using discrete fast Fourier transform (FFT).

    Compatible with jax.

    Args:
        signal (jnp.ndarray): The time series of the signal.
        sampling_frequency (float): The sampling frequency of the signal.

    Returns:
        float: the period (hours/cycle) of oscillation within the signal.
        float: the fourier analysis of the signal.
    """
    amplitude, ys_freq, ys_fourier = FFT_spectrum(signal, sampling_frequency)

    # Convert cycles/second to hours/cycle
    period = 1 / (ys_freq * 60 * 60)

    # Get the period corresponding to the maximal amplitude
    max_period = period[jnp.argmax(amplitude)]
    return max_period, (ys_freq, ys_fourier)


def FFT_spectrum(signal: jnp.ndarray, sampling_frequency: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Compute the one-dimensional discrete Fourier Transform for real input. Returns the amplitudes, frequencies and
    Fourier Transform.

    Args:
        signal (jnp.ndarray): The time series of the signal.
        sampling_frequency (float): The sampling frequency of the signal.

    Returns:
        jnp.ndarray: The amplitude of frequencies within the signal.
        jnp.ndarray: The frequencies within the signal.
        jnp.ndarray: The Fourier Transform of the signal.
    """
    # Calculate the amplitude of each frequency within the signal
    ys_fourier = jnp.fft.fft(signal)  # to normalize use norm='ortho' as an additional argument

    amplitude = 2 / signal.shape[0] * jnp.abs(ys_fourier)
    ys_freq = jnp.fft.fftfreq(signal.size, d=1 / sampling_frequency)  # Unit: cycles/second

    # Extract the positive-frequency terms -> somewhat equal to fftShift
    ys_fourier = ys_fourier[1:signal.shape[0] // 2]
    amplitude = amplitude[1:signal.shape[0] // 2]
    ys_freq = ys_freq[1:signal.shape[0] // 2]

    return amplitude, ys_freq, ys_fourier


def get_verified_FFT_frequency(signal: jnp.ndarray, sampling_frequency: float, tol: float) -> float:
    """
    Calculate the FFT period of the `signal` and compare this period to a correlation-based period. If the difference
    between the two periods exceeds `tol`, the `signal` is likely to not display any oscillations.

    Compatible with jax.

    Args:
        signal (jnp.ndarray): The time series of the signal.
        sampling_frequency (float): The sampling frequency of the signal.
        tol (float): The tolerance used to detect a difference between the signals.

    Returns:
        float: the frequency (Hz) of oscillation within the signal.
    """
    FFT_period, _ = get_FFT_period(signal, sampling_frequency)
    FFT_freq = 1 / (FFT_period * 60 * 60)

    correlation_period = get_autocorrelation_period(signal, sampling_frequency)

    if correlation_period == 0:
        warnings.warn(f"No correlation period found, returning 0.")
        return 0

    correlation_freq = 1 / (correlation_period * 60 * 60)
    if jnp.abs(FFT_freq - correlation_freq) > tol:
        warnings.warn(
            f" The difference between the frequency based on correlation ({correlation_freq}) and FFT ({FFT_freq})"
            f" exceeds the tolerance ({tol}). Returning 0.")
        return 0

    return FFT_freq


def detect_decay(signal: np.ndarray, tol: float = -1e-4) -> bool:
    """
    Detect a decaying oscillation in the signal using the gradient of the envelope around the signal.

    Not compatible with jax.

    Args:
        signal (Sequence): The time series of the signal.
        tol (float): The tolerance used to detect the decay.

    Returns:
        bool: True if the signal displays a decaying oscillation.
    """
    peaks, _ = find_peaks(signal, height=0)
    if len(peaks > 1) and np.max(peaks) < signal.size / 2:
        return True  # Return true if the peaks can only be found in the first part of the spectrum.

    try:
        return (np.gradient(signal[peaks]) < tol).any()
    except ValueError:  # ValueError is thrown if there are no oscillations in the signal.
        return True


def get_isolated_FFT_period(signal: np.ndarray, sampling_freq: float, tol: float = 0.1) -> float:
    """
    Calculate the FFT-based period of `signal` based on a single waveform. Truncating the signal (using a single
    waveform) prevents spurious frequencies from dominating the signal (e.g. due to spectral leakage).

    Not compatible with jax.

    Args:
        signal (Array): The time series of the signal.
        sampling_freq (float): The sampling frequency of the signal (Hz).
        tol (float): The tolerance used to compare the FFT-based period to the peak-based period. Throws a warning if
            the tolerance is exceeded.

    Returns:
        float: The FFT period of the signal (hours/cycle).
    """
    peaks, _ = find_peaks(signal, height=0)
    pb_period = np.mean(np.diff(peaks)) / 60  # Calculate the mean period based on the difference between peaks

    try:
        peak = signal[peaks[-2]: peaks[-1]]  # Isolate a peak for the FFT -> better results than full signal
        ft_period, _ = get_FFT_period(peak, sampling_freq)

        if abs(pb_period - ft_period) > tol:
            warnings.warn(
                f" The difference between the period based on peaks ({pb_period}) and FFT ({ft_period})"
                f" exceeds the tolerance ({tol}). Returning 0.")  # Usually arises from an unstable oscillation.
            return 0

        return ft_period

    except IndexError:  # IndexError is thrown if only one peak is found -> No stable oscillation
        return 0
