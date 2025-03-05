from typing import Union, List

import jax
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

from src.models.ODEs import CustomMLP, ODE, UDE
import equinox as eqx
import jax.numpy as jnp
import jax.random as jrandom


def plot_data(path: str, ts: jnp.ndarray, ys_train: jnp.ndarray, scatter: bool = False, alpha: float = 0.3,
              title: bool = False):
    """
    Plot the training data.

    Args:
        path (str): the path where to save the figure.
        ts (np.ndarray): the timepoints, shape: (n_timepoints, )
        ys_train (np.ndarray): the true concentrations, shape: (dataset_size, n_timepoints, n_species)
        scatter (bool): true if the datapoints should be scattered.
        alpha (float): the alpha value of the plot

    Returns:
        None
    """
    fig, axes = plt.subplots(1, 1, figsize=(6, 3))
    species = ["A", "B", "C", "D"]
    colours = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for i in range(min(ys_train.shape[-1], len(species))):
        if scatter:
            for j in range(ys_train.shape[0]):
                axes.scatter(
                    ts[j], ys_train[j, :, i], label=species[i], color=colours[i], alpha=alpha,
                )
        else:
            for j in range(ys_train.shape[0]):
                axes.plot(
                    ts[j], ys_train[j, :, i], label=species[i], color=colours[i], alpha=alpha,
                )

    axes.set_xlabel("Time [A.U.]")
    axes.set_ylabel("Concentration [A.U.]")

    plt.xticks([0, 5, 10], [])
    plt.yticks([0, 5, 10], [])

    if title:
        axes.set_title(
            r"The concentrations of different chemical species" + f"\n{ys_train.shape[0]} different reaction rates")
    handles, labels = axes.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    # axes.legend(by_label.values(), by_label.keys(), title="Chemical species")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_datapoint(path: str, ts_noise: jnp.ndarray, xs: jnp.ndarray, ts_full: jnp.ndarray, ys: jnp.ndarray,
                   alpha: float = 1, max_columns: int = 4, savefig: bool = False, species: List[str] = None):
    """
    Plot the training data.

    Args:
        path (str): the path where to save the figure.
        ts_noise (np.ndarray): the subsampled timepoints, shape: (sample_faction * n_timepoints, )
        xs (np.ndarray): the noisy concentrations, shape: (n_timepoints, n_species,)
        ts_full (np.ndarray): the  timepoints, shape: (n_timepoints, )
        ys(np.ndarray): the true concentrations, shape: (n_timepoints, n_species,)
        alpha (float): the alpha value of the plot
        savefig (bool): true if the figure should be saved on the disk
        max_columns (int): the maximal number of columns in the figure.
        species (List[str]): a list of species involved in the reaction.

    Returns
        None
    """
    n_columns = min(ys.shape[-1], max_columns)
    n_rows = max(1, int(np.ceil(ys.shape[-1] / max_columns)))
    fig, axes = plt.subplots(n_rows, n_columns, sharey='none', figsize=(3 * n_columns, 4.0 * n_rows))
    axes = axes[np.newaxis, :] if n_rows == 1 else axes
    species = [f"Species {chr(i)}" for i in np.arange(65, 90, 1, dtype=int)] if species is None else species

    for row in range(n_rows):
        for col in range(n_columns):
            i = row * max_columns + col
            if i >= ys.shape[-1]:
                break
            axes[row, col].plot(ts_full, ys[:, i], label="Modelled data", color="tab:blue", alpha=alpha)
            axes[row, col].scatter(ts_noise, xs[:, i], s=4, label="Noisy observation", color="tab:orange", alpha=alpha)
            axes[row, col].set_title(f"{species[i]}")
            axes[row, col].grid()
            axes[row, col].set_xlabel("Time [A.U.]")

        axes[row, 0].legend()
        axes[row, 0].set_ylabel("Concentration [A.U.]")

    # fig.suptitle(r"The concentrations of various chemical species")

    fig.tight_layout()
    if savefig:
        fig.savefig(path)
    return fig


def paper_plots(
        save_dir: str, suffix: str, ts: jnp.ndarray, ys: jnp.ndarray, ys_pred: np.ndarray, nn_y: np.ndarray,
        save_fig: bool = True, max_columns: int = 2, species: np.ndarray = None,
):
    """
    Plot the curve that is estimated by the model versus the training data.

    Args:
        save_dir (str): The output directory.
        suffix (str): The filename suffix.
        ts (jnp.ndarray): An array of time points of shape (n_steps, ).
        ys (jnp.ndarray): The concentrations measured during the experiments.
        ys_pred (jnp.ndarray): The concentrations predicted by the model of shape (n_steps, n_species).
        nn_y (np.ndarray): The neural network contribution.
        save_fig (bool): True if the figure needs to be saved.
        max_columns (int): The maximal number of columns of the subplots.
        species (List[str]) The names of the species that are plotted.

    Returns:
        None
    """
    subplots_adjust = 0.7

    if ys.shape[-1] == 3:
        max_columns = 3

    n_columns = min(ys.shape[-1], max_columns)
    n_rows = max(1, ys.shape[-1] // max_columns)

    # figsize=(3 * n_columns, 2 * n_rows))
    fig, axes = plt.subplots(n_rows, n_columns, sharex="col", sharey="row", figsize=(2.5 * n_columns, 2 * n_rows))
    axes = axes[np.newaxis, :] if n_rows == 1 else axes

    fig_nn_y, axes_nn_y = plt.subplots(n_rows, n_columns, sharex="col",
                                       figsize=(2.5 * n_columns, 2 * n_rows))
    axes_nn_y = axes_nn_y[np.newaxis, :] if n_rows == 1 else axes_nn_y

    species = [f"Species {chr(i)}" for i in np.arange(65, 90, 1, dtype=int)] if species is None else species
    for row in range(n_rows):
        for col in range(n_columns):
            i = row * 2 + col

            # axes[row, col].plot(ts[0, :], ys[0, :, i], c="dodgerblue", label="Measurement")
            # axes[row, col].plot(ts[0, :], ys_pred[:, i], c="crimson", linestyle='--', label="Prediction")
            #
            # axes_nn_y[row, col].plot(ts[0, :], nn_y[:, i], c="tab:green", label="NN contribution\n per t")

            axes[row, col].plot(ts[0, :], ys[0, :, i], c="dodgerblue", label="Measurement")
            axes[row, col].plot(ts[0, :], ys_pred[:, i], c="crimson", linestyle='--', label="Prediction")

            axes_nn_y[row, col].plot(ts[0, :], nn_y[:, i], c="tab:green", label="NN contribution\n per t")

            axes[row, col].set_title(f"{species[i]}")
            axes[row, col].grid()

            axes_nn_y[row, col].set_title(f"{species[i]}")
            axes_nn_y[row, col].grid()

    fig.supxlabel("Time (min)", x=0.5)
    fig.supylabel("Concentration (mM)")

    fig_nn_y.supxlabel("Time (min)", x=0.5)
    fig_nn_y.supylabel("Neural network contribution (mM)")

    fig_nn_y.tight_layout()
    fig.tight_layout()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(0.95, -0.05), loc='lower right')

    if save_fig:
        fig.savefig(save_dir + 'paper_plots' + suffix, bbox_inches="tight")
        fig_nn_y.savefig(save_dir + 'nn_contribution' + suffix, bbox_inches="tight")
        plt.show()
        plt.close(fig)
        plt.close(fig_nn_y)
    return fig


def plot_loss(path, train_loss: np.ndarray, eval_loss: np.ndarray) -> None:
    """
    Plot the train and evaluation loss.

    Args:
        path (str): the filename where to save the plot
        train_loss (np.ndarray): the training loss of shape (n_samples, )
        eval_loss (np.ndarray): the evaluation loss of shape (n_samples, )

    Returns
        None
    """
    fig, axes = plt.subplots(1, 1)
    axes.plot(
        range(train_loss.shape[0]), train_loss, label="train loss",
    )
    axes.plot(
        range(eval_loss.shape[0]), eval_loss, label="validation loss",
    )
    axes.legend()
    axes.set_xlabel("Iteration")
    axes.set_ylabel("Average mean squared error")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def visualize(model: eqx.Module, path: str = "", figsize: int = 5,
              save_fig: bool = False) -> plt.Figure:
    """
    Visualize the weights of the MultiLayer Perceptron `model`.
    Code for the colourbar adapted from
    https://matplotlib.org/stable/gallery/images_contours_and_fields/multi_image.html


    Args:
        model (Union[eqx.nn.MLP, CustomMLP]): an equinox multilayer perceptron.
        path (str): The destination path.
        figsize (int): The figure height (the width is scaled automatically given the number of layers in the model)
        save_fig (bool): True if the figure should be saved. Default = False.

    Returns:
        plt.Figure: the figure.
    """
    n_cols = len([layer for layer in model.layers if len(layer.weight.shape) > 1])
    layer_width, data_size = model.layers[1].weight.shape
    pixel_width = (n_cols - 1) * layer_width + data_size
    pixel_height = layer_width
    pixel_ratio = pixel_width / pixel_height

    fig, axes = plt.subplots(nrows=1, ncols=n_cols, figsize=(figsize * pixel_ratio, figsize))

    index_shift = 0
    images = []
    for i, layer in enumerate(model.layers):
        if len(layer.weight.shape) > 1:  # skip normalization layer with shape (input_shape, )
            height, width = layer.weight.shape
            images.append(axes[i + index_shift].imshow(layer.weight, aspect='auto', cmap=plt.cm.RdBu))
            axes[i + index_shift].set_xticks([0, width])
            axes[i + index_shift].set_yticks([0, height])
            axes[i + index_shift].set_title(f"({height}, {width})")

            for item in ([axes[i + index_shift].title, axes[i + index_shift].xaxis.label,
                          axes[i + index_shift].yaxis.label] +
                         axes[i + index_shift].get_xticklabels() + axes[i + index_shift].get_yticklabels()):
                item.set_fontsize(20)

        else:
            index_shift -= 1

    fig.tight_layout()

    # Find the min and max of all colors for use in setting the color scale.
    vmin = min(image.get_array().min() for image in images)
    vmax = max(image.get_array().max() for image in images)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    for im in images:
        im.set_norm(norm)

    fig.colorbar(images[0], ax=axes[-1], orientation='vertical', fraction=.1)

    def update(changed_image):
        for image in images:
            if (changed_image.get_cmap() != image.get_cmap()
                    or changed_image.get_clim() != image.get_clim()):
                image.set_cmap(changed_image.get_cmap())
                image.set_clim(changed_image.get_clim())

    for im in images:
        im.callbacks.connect('changed', update)

    if save_fig:
        if path == "":
            print("No path specified to save the figure, please specify the path. ")
        else:
            fig.savefig(path, bbox_inches="tight")
    return fig


def plot_performance(model: Union[ODE, UDE], phase: int, length_size: float, ts_val: jax.Array, xs_val: jax.Array,
                     flow_val: jax.Array, val_key: jrandom.PRNGKey, save_dir: str, suffix: str):
    """
    Plot the performance of the `model`.

    Args:
        model (Union[ODE, UDE]): The model to test.
        phase (int): The phase (used in plot description).
        length_size (float): The temporal limit.
        ts_val (jax.Array): The validation timepoints.
        xs_val (jax.Array): The timepoints of the training data.
        flow_val (jax.Array): The validation flow.
        val_key (jrandom.PRNGKey): The key for validation.
        save_dir (str): The output directory.
        suffix (str): The filename suffix.

    Returns:
        None
    """
    if flow_val is not None:
        ys_val = model(ts_val[0], xs_val[0], val_key, inference=True, flow_in=flow_val[0])
    else:
        ys_val = model(ts_val[0], xs_val[0], val_key, inference=True)
    fig, ax = plt.subplots(1, 1)
    ax.plot(ts_val[0], xs_val[0], label="Ground truth", color='tab:red')

    if hasattr(model, "reaction"):
        ax.plot(ts_val[0], ys_val[:, model.reaction.measured_species], label="Predictions", color="tab:blue")
    else:
        ax.plot(ts_val[0], ys_val[:, 0], label="Predictions", color="tab:blue")
    ax.axvline(ts_val[0, int(length_size * ts_val.shape[1]) - 1], linewidth=0.2, label="Temporal training limit",
               color='tab:orange')
    handles, labels = ax.get_legend_handles_labels()
    unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
    ax.legend(*zip(*unique))
    ax.set_xlabel("time (hour)")
    ax.set_ylabel("Concentration")
    # ax.set_ylim(0, 0.25)
    fig.tight_layout()
    fig.savefig(save_dir + "training_results" + suffix + f"/predictions_phase_{phase}" + ".pdf")
    ax.set_title(f"length size: {length_size}")
    plt.close(fig)
