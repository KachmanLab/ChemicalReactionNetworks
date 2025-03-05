import time
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from src.utils.FFT import detect_decay, get_isolated_FFT_period
from plot_functions import plot_phase_diagram, truncate_colormap


def main():
    # Create custom cmap
    red_yellow_green = truncate_colormap(plt.get_cmap('nipy_spectral'), 0.50, 0.95)

    # Load the data
    phase = np.load('./phase_diagram/data/FFT_phase_diagram_nODE_half.npy')

    fig, ax = plot_phase_diagram(phase, red_yellow_green, show_experiments=True)

    plt.title("Select the point of interest", fontsize=16)
    plt.draw()

    # Select the points of interest
    pts = plt.ginput(1, timeout=-1)[0]
    print(f"Selected: {pts}")
    time.sleep(1)
    plt.close(fig)

    plot_signal(phase, pts, './phase_diagram/data/time_series_nODE.npy')
    get_oscillation_from_selection(phase, pts, './phase_diagram/data/time_series_ODE.npy')


def plot_signal(phase: np.ndarray, loc: Tuple[int, int], oscillations_path: str) -> None:
    """
    Plot the signal to inspect the period and selected peaks.

    Args:
        phase (np.ndarray): The phase diagram containing the periods of all oscillations.
        loc (Tuple): The y and x coordinates that have been selected in the phase diagram.
        oscillations_path (str): The path to the separate signals that correspond to the locations in the phase diagram.
    Returns:
        None
    """
    signal, _ = signal_from_selection(phase, loc, oscillations_path)
    peaks, _ = find_peaks(signal, height=0)
    initial_phase = 0.4 * 24
    ts = np.linspace(initial_phase, 24, signal.size)
    plt.plot(ts, signal, label='signal')
    plt.scatter(ts[peaks], signal[peaks], marker='x', label="detected peaks", color='tab:orange')
    plt.plot(ts[peaks], signal[peaks], label='envelope', color='tab:orange')
    plt.grid()
    plt.xlabel("Time (a.u.)")
    plt.ylabel("Concentration ([M])")
    plt.legend()
    plt.show()


def get_oscillation_from_selection(phase: np.ndarray, loc: Tuple[int, int], oscillations_path: str) -> None:
    """
    Get the oscillating signal from the selection (loc) within the phase diagram. This function assumes that the phase
    diagram is calculated for some `num` of

        fmoc_piperidine = jnp.linspace(0.00, 0.25, num)

        phenyl_acetate = jnp.linspace(0.00, 2.5, num)
    Args:
        phase (np.ndarray): The phase diagram containing the periods of all oscillations.
        loc (Tuple): The y and x coordinates that have been selected in the phase diagram.
        oscillations_path (str): The path to the separate signals that correspond to the locations in the phase diagram.

    Returns:
        None.
    """
    oscillation, sampling_freq = signal_from_selection(phase, loc, oscillations_path)

    decay = detect_decay(oscillation)
    fft_period = None if decay else get_isolated_FFT_period(oscillation, sampling_freq)

    print(f"Decaying oscillation: {decay}.")
    print(f"FFT period: {fft_period}")


def signal_from_selection(phase: np.ndarray, loc: Tuple[int, int], oscillations_path: str) -> Tuple[np.ndarray, float]:
    """
    Get the signal from the selection (loc) within the phase diagram (phase) given the oscillations path.
    Args:
        phase (np.ndarray): The phase diagram containing the periods of all oscillations.
        loc (Tuple): The y and x coordinates that have been selected in the phase diagram.
        oscillations_path (str): The path to the separate signals that correspond to the locations in the phase diagram.

    Returns:
        np.ndarray: The signal.
        float: The sampling frequency (fixed at 1/60 Hz.)
    """
    y, x = loc
    max_x = 2.5
    max_y = 0.25
    init_fraction = 0.4

    loc_x = int(x / max_x * phase.shape[0])
    loc_y = int(y / max_y * phase.shape[1])

    sampling_freq = 1 / 60  # Hz
    oscillations = np.load(oscillations_path)
    w, h, N, s = oscillations.shape
    initialization = int(init_fraction * N)

    # oscillation = oscillations[loc_y, loc_x, initialization:, 1]
    oscillation = oscillations[loc_y, loc_x, initialization:, 1]
    return oscillation, sampling_freq


if __name__ == '__main__':
    main()
