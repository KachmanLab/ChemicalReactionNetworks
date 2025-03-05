import numpy as np
import matplotlib.pyplot as plt

from plot_functions import plot_phase_diagram, truncate_colormap
from src.utils.FFT import get_isolated_FFT_period, detect_decay


def main():
    # Parameters
    sampling_frequency = 1 / 60  # Hz
    init_fraction = 0.4
    output_folder = r"./phase_diagram/data/"
    output_file = r"nODE_half"

    # Load the oscillation data
    oscillations_path = f'./phase_diagram/data/time_series_{output_file}.npy'
    oscillations = np.load(oscillations_path)
    w, h, N, s = oscillations.shape

    initialization = int(init_fraction * N)  # Initial phase not considered in FFT (no oscillations)

    phase_diagram = np.zeros((w, h))
    for i in range(w):
        for j in range(h):

            signal = oscillations[i, j, initialization:, 1]  # Fmoc-piperidine

            if detect_decay(signal):
                # Return 0 if the oscillation is decaying
                phase_diagram[i, j] = 0
            else:
                # Calculate the FFT period of the oscillation
                phase_diagram[i, j] = get_isolated_FFT_period(signal, sampling_frequency)

    np.save(f'{output_folder}/FFT_phase_diagram_{output_file}', phase_diagram)

    # Create custom cmap
    red_yellow_green = truncate_colormap(plt.get_cmap('nipy_spectral'), 0.50, 0.95)

    fig, ax = plot_phase_diagram(phase_diagram, red_yellow_green)
    plt.show()


if __name__ == '__main__':
    main()
