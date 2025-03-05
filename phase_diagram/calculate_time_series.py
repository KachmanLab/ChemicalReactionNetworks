import os
from typing import Union

import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import jax.random as jrandom
import diffrax

from src.data.ReactionWrapper import ReactionWrapper
from src.models.save import load
from src.models import ODE, NeuralODE

from src.data.vector_field import OscillatingAminocatalysis
from train_files.oscillations.standard import train_standard, configuration
from experimental_paper_plots import make_prediction, plot_prediction

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

model_file = r'./trained_models/oscillations/standard/flow_LSTM_normal_half.eqx'  # Path to the trained model
data_file = r"./figure_3.csv"  # Path to the experimental data

key = jrandom.PRNGKey(100)

output_folder = r"./phase_diagram/figures"
output_file = r"ODE"


def main():
    num = 51
    # Multiplier used to counter the stiffness within the data (scale=day)
    multiplier = 60 * 60 * 24

    # The fraction of time points that are discarded from the start of the array.
    init_fraction = 0.4

    # Plot the model performance
    plot_performance = False

    if plot_performance:
        # Read the experimental data
        df = pd.read_csv(data_file)

        # Load the model
        reaction = OscillatingAminocatalysis(k_scale=0.0, multiplier=multiplier)  # Theoretical vector field
        model = load_model(False, reaction, model_file)

        # Plot the model predictions
        model_y, _, ts, xs, ys_theoretical = make_prediction(df, model, multiplier, reaction,
                                                             calculate_contribution=False)
        plot_prediction(ts, jnp.array(xs), model_y, reaction, "Time (day)", "Concentration (M)",
                        r'./test/prediction_check.pdf', ys_theoretical=ys_theoretical, n_rows=1, n_cols=3)

    phase_diagram(key, multiplier, num=num)


def phase_diagram(random_key: jrandom.PRNGKey, multiplier: int, N: int = 1440, sampling_frequency: float = 1 / 60,
                  num: int = 25, ):  # init_fraction = 0.4
    """

    Args:
        random_key (jrandom.PRNGKey): A jax.random PRNGkey for reproducibility.
        multiplier (int): The multiplier used for making predictions with the (neural) ODE.
        N (int): The total number of predicted time points.
        sampling_frequency (float): The sampling frequency of the time points. Default is 1/60 Hz (1 sample per minute)
        num (int): The square root of the number of experiments to include in the phase diagram. Default is 25.

    Returns:
        None
    """
    # Set fourier parameters
    T = 1 / sampling_frequency  # Sample spacing (Unit: Seconds)

    # Create linear sampling space
    ts = jnp.linspace(0, N * T, N)  # Unit: Seconds

    # Convert seconds to days for the application of the neural ODE
    ts_days = ts / multiplier  # Unit: days

    # Create grid
    fmoc_piperidine = jnp.linspace(0.00, 0.25, num)
    phenyl_acetate = jnp.linspace(0.00, 2.5, num)

    time_series = np.zeros((num, num, N, 7))

    # Calculate periods
    for i, FP in enumerate(tqdm(fmoc_piperidine, desc='Calculating oscillation periods')):
        for j, PA in enumerate(tqdm(phenyl_acetate, leave=False)):
            # Reaction setup
            y_in = jnp.array([0, FP, 30e-3, PA, 0, 0, 0])  # Change the concentrations in flow
            reaction = OscillatingAminocatalysis(k_scale=0.0, multiplier=multiplier, y_in=y_in)

            # Create the model and make predictions
            model = load_model(False, reaction, model_file)
            ys = model(ts_days, reaction.y0()[np.newaxis, :], inference=True, key=random_key)

            time_series[i, j, :] = ys

            del model, reaction
            jax.clear_caches()

    np.save(f'{output_folder}/time_series_{output_file}.npy', time_series)


def load_model(neural: bool, reaction: ReactionWrapper, path: str = None, verbose: bool = False) -> Union[
    ODE, NeuralODE]:
    """
    Load the model from the model file provided with `path`. If 'neural' is False, an ODE is loaded and the path
    argument is not considered.

    Args:
        neural (bool): True if a neural ODE has to be loaded. Loads an ODE if False.
        reaction (ReactionWrapper): The reaction to load with the model.
        path (str): The path to the saved model. If not provided and neural is True, a new nODE is trained. Argument
            not considered if neural is False. Default is None.
        verbose (bool): True if the function should provide informative print statements. Default is False.

    Returns:
        Union[ODE, NeuralODE]: The loaded model.
    """
    if neural:
        # Train or load the neural ODE
        if os.path.isfile(path):
            model = load(path, reaction)
            if verbose:
                print(f"Loaded model from {path}")
        else:
            print(f"Could not find the model at {path}.\nTraining model...")
            model = train_standard(config=configuration)

        return model

    else:
        return ODE(reaction=reaction, solver=getattr(diffrax, "Kvaerno5")(), atol=1e-8, rtol=1e-8)


def plot_spectra(ts, ys_fourier, ys_freq, multiplier):
    """
    Plot the amplitude and phase spectra of the FFT signal.

    Args:
        ts (jnp.ndarray): The timepoints of the signal.
        ys_fourier (np.ndarray): The result of FFT.
        ys_freq (np.ndarray): The frequencies corresponding to the FFT.
        multiplier (float): The multiplier used for making predictions with the (neural) ODE (now for rescaling).

    Returns:
        None
    """
    # Plot the spectrum
    N = ts.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    axes[0].plot(ys_freq / multiplier, 2 / N * np.abs(ys_fourier), label='amplitude')
    axes[0].set_ylabel("Amplitude")
    axes[0].grid()
    axes[0].legend()
    axes[1].plot(ys_freq, np.angle(ys_fourier), label='phase', color='tab:orange', )
    axes[1].set_ylabel("Phase")
    axes[1].grid()
    axes[1].legend()
    fig.supxlabel("DFT sample frequency (Hz)")
    plt.tight_layout()
    fig.savefig(r'./test/spectra.pdf', bbox_inches="tight")

    # Plot a zoomed part of the spectrum
    N = 200
    fig, axes = plt.subplots(1, 1, figsize=(9, 5))
    axes.scatter(ys_freq[1:N // 2], 2 / N * np.abs(ys_fourier[1:N // 2]), )
    axes.vlines(x=ys_freq[1:N // 2], ymin=np.zeros(N // 2 - 1), ymax=2 / N * np.abs(ys_fourier[1:N // 2]), )
    axes.set_ylabel("Amplitude")
    axes.grid()
    fig.supxlabel("DFT sample frequency (cycles/day)")
    plt.tight_layout()
    fig.savefig(r'./test/zoomed_spectrum.pdf', bbox_inches="tight")
    plt.show()


def plot_predictions(ts, signal, xlabel: str = "Time (days)", ylabel: str = "[FP] (M)"):
    """
    Plot the signal.
    Args:
        ts (jnp.ndarray): The timepoints of the signal.
        signal (jnp.ndarray): The signal.
        xlabel (str): The x label of the plot.
        ylabel (str) The y label of the plot.

    Returns:

    """
    fig, axes = plt.subplots(1, 1)
    axes.plot(np.array(ts), np.array(signal))
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.grid()
    fig.savefig(r'./test/predictions.pdf', bbox_inches="tight")
    plt.show()


if __name__ == '__main__':
    main()
