from typing import List

import jax
import jax.numpy as jnp
import jax.random as jrandom
import diffrax

import numpy as np
import pandas as pd
from tqdm import tqdm

import matplotlib.pyplot as plt

from src.models.save import load
from src.models import ODE, nn_contribution, UDE
from src.data import experimental, vector_field, ReactionWrapper

np.random.seed(42)

# parameters
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)


def main():
    extension = '.pdf'
    sp_data_file = r"figure_2.csv"

    standard_file = r'trained_models/single_pulse/standard/LSTM_single_pulse.eqx'
    open_system_file = r'trained_models/single_pulse/open_system/single_pulse_LSTM_open_system.eqx'
    missing_reactions_file = r'trained_models/single_pulse/missing_reactions/single_pulse_LSTM_missing_reactions.eqx'

    sp_files = [standard_file, open_system_file, missing_reactions_file]
    sp_reactions = [vector_field.Aminocatalysis, vector_field.OpenAminocatalysis, vector_field.MissingAminocatalysis]

    # single_pulse_paper_plots(sp_data_file, sp_files, sp_reactions, extension)

    o_data_file = r"figure_3.csv"

    o_standard_file = r'./trained_models/oscillations/standard/flow_LSTM_normal_full.eqx'
    o_open_system_file = r'trained_models/oscillations/open_system/flow_LSTM_open_system_full.eqx'
    o_missing_reactions_file = (r'./trained_models/oscillations/missing_reactions'
                                r'/flow_LSTM_missing_initial.eqx')

    o_model_files = [o_standard_file]  # [o_standard_file, o_open_system_file, o_missing_reactions_file]
    o_reactions = [vector_field.OscillatingAminocatalysis]
    # o_reactions = [vector_field.OscillatingAminocatalysis, vector_field.OpenOscillatingAminocatalysis,
    #                vector_field.MissingOscillatingAminocatalysis]

    oscillating_paper_plots(o_data_file, o_model_files, o_reactions, extension)
    # subtraction_plot(o_data_file, [o_standard_file, o_open_system_file],
    #                  [vector_field.OscillatingAminocatalysis, vector_field.OpenOscillatingAminocatalysis],
    #                  extension)


def subtraction_plot(data_file: str, model_files: List[str], reactions: List, extension: str = None):
    """
    Plot the result of the subtraction of two phase diagrams.

    Args:
        data_file (str): The location of the phase diagram data.
        model_files (List[str]): The saved models.
        reactions (List): The list of reactions (vector fields).
        extension (str): Not used.

    Returns:
        None
    """
    ys_theoretical = []
    for model_file, reaction_builder in tqdm(zip(model_files, reactions), desc="Creating plots",
                                             total=len(model_files)):
        save_dir = '/'.join(model_file.split('/')[:-1]) + '/'

        # Read the experimental data
        df = pd.read_csv(data_file)

        # Initialize the theoretical vector field
        multiplier = 60 * 60 * 24
        reaction = reaction_builder(k_scale=0.0, multiplier=multiplier)
        ts, xs = experimental.rescale_oscillations(df, multiplier)

        # Set initial inputs
        x0 = np.array([[0, 100e-3, 30e-3, 1.8, 5e-3, 0, 0]])

        model = ODE(
            args=tuple(reaction.loc_k),
            reaction=reaction,
            solver=getattr(diffrax, "Kvaerno5")(),
            atol=1e-8,
            rtol=1e-8,
        )

        ys_theoretical.append(model(ts, x0, key=jrandom.PRNGKey(0)))

    difference = ys_theoretical[0] - ys_theoretical[1]
    fig, ax = plt.subplots(1, 1)
    ax.plot(np.array(ts), difference[:, 5])
    ax.set_xlabel("Time (hour)")
    ax.set_xticks(np.arange(0, ts[-1], 0.25))
    ax.set_ylabel("Difference in dibenzofulvene concentration (M)")
    ax.grid()
    plt.show()


def oscillating_paper_plots(data_file: str, model_files: List[str], reactions: List, extension: str):
    """
    Create the paper figures for the oscillating data and experiments.

    Args:
        data_file (str): The path to the data that was used to create figure 2 of
            https://www.nature.com/articles/s41586-023-06310-2.
        model_files (List[str]): The paths to the trained models.
        reactions (List[ReactionWrapper]): The reactions that the models have been trained upon. Note, the order of the
            reactions should match the order of the models.
        extension (str): The file extension to use when saving the models, such as "pdf" or "png".

    Returns:
        None
    """
    for model_file, reaction_builder in tqdm(zip(model_files, reactions), desc="Creating plots",
                                             total=len(model_files)):
        save_dir = '/'.join(model_file.split('/')[:-1]) + '/'

        # Read the experimental data
        df = pd.read_csv(data_file)

        # Initialize the theoretical vector field
        multiplier = 60 * 60 * 24
        reaction = reaction_builder(k_scale=0.0, multiplier=multiplier)

        # Load the neural ODE
        model_loaded = load(model_file, reaction)

        plot_single_oscillation(df, reaction, multiplier, model_loaded, extension, save_dir)


def plot_single_oscillation(df: pd.DataFrame, reaction: ReactionWrapper, multiplier: float, model: UDE, extension: str,
                            save_dir: str):
    """
    Plot a single oscillation.

    Args:
        df (pd.DataFrame): The dataframe containing the experimental data.
        reaction (ReactionWrapper): The reaction vector field.
        multiplier (float): The temporal multiplier.
        model (UDE): The model to plot.
        extension (str): The file extension.
        save_dir (str): The output directory.

    Returns:
        None.
    """
    model_y, nn_y, ts, xs, ys_theoretical = make_prediction(df, model, multiplier, reaction)
    plot_prediction(ts, jnp.array(xs), model_y, reaction, "Time (day)", "Concentration (M)",
                    save_dir + 'paper_plots' + extension, ys_theoretical=ys_theoretical, n_rows=1, n_cols=3)
    plot_nn_contribution(ts, nn_y, reaction, "Time (day)", "Neural network contribution (M)",
                         save_dir + 'nn_contribution' + extension, n_rows=1, n_cols=3)


def make_prediction(df: pd.DataFrame, model: UDE, multiplier: float, reaction: ReactionWrapper,
                    calculate_contribution: bool = True):
    """
    Make a prediction with `model`.

    Args:
        df (pd.DataFrame): The dataframe containing the experimental data.
        model (UDE): The model to predict with.
        multiplier (float): The factor to scale the experimental data with.
        reaction (ReactionWrapper): The reaction describing the experimental data.
        calculate_contribution (bool): True if the network contribution needs to be calculated.

    Returns:

    """
    ts, xs = experimental.rescale_oscillations(df, multiplier)
    # Set initial inputs
    x0 = np.array([[0, 100e-3, 30e-3, 1.8, 5e-3, 0, 0]])
    # Make predictions
    model_y = model(ts, x0, inference=True, key=jrandom.PRNGKey(100))
    if calculate_contribution:
        nn_y, nn_args = nn_contribution(ts=ts, y_pred=model_y, model=model, reaction=reaction,
                                        key=jrandom.PRNGKey(101), n_k=reaction.n_k, split_output=False)
    else:
        nn_y, nn_args = (None, None)
    # Make predictions with just the theoretical vector field
    model = ODE(
        reaction=reaction,
        solver=getattr(diffrax, "Kvaerno5")(),
        atol=1e-8,
        rtol=1e-8,
    )
    ys_theoretical = model(ts, x0, key=jrandom.PRNGKey(0), flow_in=None)
    return model_y, nn_y, ts, xs, ys_theoretical


def single_pulse_paper_plots(data_file: str, model_files: List[str], reactions: List, extension: str):
    """
    Create the paper figures for the single-pulse data and experiments.

    Args:
        data_file (str): The path to the data that was used to create figure 2 of
            https://www.nature.com/articles/s41586-023-06310-2.
        model_files (List[str]): The paths to the trained models.
        reactions (List[ReactionWrapper]): The reactions that the models have been trained upon. Note, the order of the
            reactions should match the order of the models.
        extension (str): The file extension to use when saving the models, such as "pdf" or "png".

    Returns:
        None
    """
    for model_file, reaction_builder in zip(model_files, reactions):
        save_dir = '/'.join(model_file.split('/')[:-1]) + '/'

        # Read the experimental data
        ts, xs = experimental.read_data(data_file, 1)

        # Initialize the theoretical vector field
        multiplier = 60 * 60
        reaction = reaction_builder(k_scale=0.0, multiplier=multiplier)
        ts = jnp.array(ts / multiplier)

        # Set initial inputs
        x0 = np.array([[0, 100e-3, 5e-3, 1, 5e-3, 0, 0]])

        # Load the neural ODE
        model_loaded = load(model_file, reaction)

        # Make predictions
        model_y = model_loaded(ts, x0, inference=True, key=jrandom.PRNGKey(100))
        nn_y, nn_args = nn_contribution(ts=ts, y_pred=model_y, model=model_loaded, reaction=reaction,
                                        key=jrandom.PRNGKey(101), n_k=reaction.n_k, split_output=False)

        # Make predictions with just the theoretical vector field
        model = ODE(
            args=tuple(reaction.loc_k),
            reaction=reaction,
            solver=getattr(diffrax, "Kvaerno5")(),
            atol=1e-8,
            rtol=1e-8,
        )

        ys_theoretical = model(ts, x0, key=jrandom.PRNGKey(0))

        plot_prediction(ts, jnp.array(xs), model_y, reaction, "Time (hour)", "Concentration (M)",
                        save_dir + 'paper_plots' + extension, ys_theoretical=ys_theoretical)
        plot_nn_contribution(ts, nn_y, reaction, "Time (hour)", "Neural network contribution (M)",
                             save_dir + 'nn_contribution' + extension)


def plot_nn_contribution(ts: jnp.ndarray, nn_ys: np.ndarray, reaction: ReactionWrapper, xlabel: str, ylabel: str,
                         save_path, n_rows: int = 2, n_cols: int = 2):
    """
        Plot the contributions of the model over time.

        Args:
            ts (jnp.ndarray): An array of time points of shape (n_steps, ).
            nn_ys (jnp.ndarray): The contribution of the neural network (n_steps, n_measured_species).
            reaction (Reactionwrapper): The reaction that is fit.
            xlabel (str): The x label.
            ylabel (str): The y label.
            save_path (str): The path to save the figure.
            n_rows (int): The number of rows in the figure.
            n_cols (int): The number of columns in the figure.

        Returns:
            None
    """
    fig, axes = plt.subplots(n_rows, n_cols, sharex="col", figsize=(2.5 * n_cols, 2 * n_rows))

    # Make indexing compatible with 2D loop if the figure is 1D
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    species = np.array(reaction.species_names)[reaction.measured_species]
    for row in range(n_rows):
        for col in range(n_cols):
            i = row * n_cols + col

            plot_individual_contributions(ts, nn_ys[:, i], xlabel, ylabel, species[i], save_path)

            axes[row, col].plot(ts, nn_ys[:, i], c="tab:green", label="$df_\\theta$/$dt$")

            axes[row, col].set_title(f"{species[i]}")
            axes[row, col].set_xticks(np.arange(0, ts[-1], 0.25))
            axes[row, col].grid()
    fig.supxlabel(xlabel, x=0.5)
    fig.supylabel(ylabel)
    fig.tight_layout()

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(0.5, -0.05), loc='center', ncol=1)  # 0.95

    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_individual_species(ts: jnp.ndarray, ys: jnp.ndarray, ys_pred: jnp.ndarray, xlabel: str, ylabel: str,
                            species: str, save_path: str, ys_theoretical: jnp.ndarray = None):
    """
        Plot the curve that is estimated by the model versus the training data, in individual panes.

        Args:
            ts (jnp.ndarray): An array of time points of shape (n_steps, ).
            ys (jnp.ndarray): The concentrations measured during the experiments of shape (n_steps, 1).
            ys_pred (jnp.ndarray): The concentrations predicted by the model of shape (n_steps, 1).
            xlabel (str): The x label.
            ylabel (str): The y label.
            species (str): The species name.
            save_path (str): The path to save the figure.
            ys_theoretical (jnp.ndarray): The concentrations predicted according to the theoretical vector field of
                shape (n_steps, 1).

        Returns:
            plt.Axes
    """
    fig, axes = plt.subplots(1, 1, figsize=(3.57, 2.85))
    fill_ax(axes, ts, ys, ys_pred, ys_theoretical)

    root, path, extension = str.split(save_path, '.')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.legend(title=species)
    fig.savefig("." + path + f"_{species}." + extension, bbox_inches="tight")
    plt.close(fig)


def plot_individual_contributions(ts: jnp.ndarray, nn_ys: np.ndarray, xlabel: str, ylabel: str,
                                  species: str, save_path: str):
    """
        Plot the curve that represents the neural network contribution, in individual panes.

        Args:
            ts (jnp.ndarray): An array of time points of shape (n_steps, ).
            nn_ys (jnp.ndarray): The contribution of the neural network (n_steps, 1).
            xlabel (str): The x label.
            ylabel (str): The y label.
            species (str): The species name.
            save_path (str): The path to save the figure.


        Returns:
            plt.Axes
    """
    fig, axes = plt.subplots(1, 1, figsize=(3.57, 2.85))
    axes.plot(ts, nn_ys, label="$df_\\theta$/$dt$", c='tab:green')
    axes.set_xticks(np.arange(0, ts[-1], 0.25))
    axes.grid()

    root, path, extension = str.split(save_path, '.')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.legend(title=species)
    fig.savefig("." + path + f"_{species}_nn." + extension, bbox_inches="tight")
    plt.close(fig)


def fill_ax(axes: plt.Axes, ts: jnp.ndarray, ys: jnp.ndarray, ys_pred: jnp.ndarray,
            ys_theoretical: jnp.ndarray) -> None:
    """
    Plot the experimental data, nODE predictions and predictions from the theoretical model on a single ax.
    Args:
        axes (plt.Axes): The axes to plot on.
        ts (jnp.ndarray): An array of time points of shape (n_steps, ).
        ys (jnp.ndarray): The concentrations measured during the experiments of shape (n_steps, 1).
        ys_pred (jnp.ndarray): The concentrations predicted by the model of shape (n_steps, 1).
        ys_theoretical (jnp.ndarray): The concentrations predicted according to the theoretical vector field of
                shape (n_steps, 1).

    Returns:
        None
    """
    axes.plot(ts, ys, c="dodgerblue", label="Measurement")
    axes.plot(ts, ys_pred, c="crimson", linestyle='--', label="nODE prediction")
    if ys_theoretical is not None:
        axes.plot(ts, ys_theoretical, c="tab:green",
                  linestyle='dashdot', label="$h_\kappa$ prediction")
    axes.set_xticks(np.arange(0, ts[-1], 0.25))
    axes.grid()


def plot_prediction(ts: jnp.ndarray, ys: jnp.ndarray, ys_pred: jnp.ndarray, reaction: ReactionWrapper, xlabel: str,
                    ylabel: str, save_path: str, ys_theoretical: jnp.ndarray = None, n_rows: int = 2, n_cols: int = 2):
    """
        Plot the curve that is estimated by the model versus the training data.

        Args:
            ts (jnp.ndarray): An array of time points of shape (n_steps, ).
            ys (jnp.ndarray): The concentrations measured during the experiments of shape (n_steps, n_species).
            ys_pred (jnp.ndarray): The concentrations predicted by the model of shape (n_steps, n_species).
            reaction (ReactionWrapper): The reaction that is fit.
            xlabel (str): The x label.
            ylabel (str): The y label.
            save_path (str): The path to save the figure.
            ys_theoretical (jnp.ndarray): The concentrations predicted according to the theoretical vector field of
                shape (n_steps, n_species).
            n_rows (int): The number of rows in the figure.
            n_cols (int): The number of columns in the figure.

        Returns:
            None
        """
    fig, axes = plt.subplots(n_rows, n_cols, sharex="col", sharey="row", figsize=(2.5 * n_cols, 2 * n_rows))

    # Make indexing compatible with 2D loop if the figure is 1D
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    species = np.array(reaction.species_names)[reaction.measured_species]
    for row in range(n_rows):
        for col in range(n_cols):
            i = row * n_cols + col

            ys_t_s = ys_theoretical[:, reaction.measured_species][:, i] if ys_theoretical is not None else None
            plot_individual_species(ts, ys[:, i], ys_pred[:, reaction.measured_species][:, i], xlabel, ylabel,
                                    species[i], save_path, ys_t_s)
            fill_ax(axes[row, col], ts, ys[:, i], ys_pred[:, reaction.measured_species][:, i], ys_t_s)
            axes[row, col].set_title(f"{species[i]}")

    fig.supxlabel(xlabel, x=0.5)
    fig.supylabel(ylabel)
    fig.tight_layout()

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(0.5, -0.05), loc='center', ncol=3)  # 0.95
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == '__main__':
    main()
