import os
import datetime
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import diffrax
import jax.random as jrandom
import numpy as np
import pandas as pd

from src.data import experimental, vector_field
from src.data.ReactionWrapper import ReactionWrapper
from src.models import UDE, train_loop, ODE
from src.utils import activations
from src.models.save import save

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

# Bigger model
# Training until 0.2 leads to decay

configuration = {
    "solver": "Kvaerno5",
    # "length_strategy": (0.1, 0.2, 0.3, 0.4,),  # 0.6, 1),
    # "loss_slice": ((0.05, 0.1), (0.05, 0.2), (0.05, 0.3), (0.05, 0.4)),
    "length_strategy": (0.2, 0.3, 0.4,),  # 0.6, 1),
    "loss_slice": ((0.05, 0.2), (0.05, 0.3), (0.05, 0.4)),
    "steps_strategy": (35, 35, 35, 35, 35,),
    "lr_strategy": (6e-1, 6e-1, 6e-1, 6e-2, 8e-2,),
    "optimizer": 'sgd',
    "batch_size": 64,
    "hidden_dimension": 32,
    "n_hidden_layers": 3,
    "layer_size": 32,
    'activation': 'identity',
    "train_size": 1000,
    "val_size": 10,
    "dropout_rate": 0.0,
    "test_size": 10,
    "network": "STACKEDLSTM",
    "series_length": 'single',
    "scheduler": "cosine_onecycle_schedule",  # lr
    "loss": "huber_loss"  # -> Squared error gives stable oscillations
}


def main(config):
    # parameters
    np.random.seed(10)
    random_key = jrandom.PRNGKey(1)

    data_dampened = r'./MTH_10_240_1.txt'
    flow_dampened = jnp.array([[0, 120e-3, 30e-3, 1.8, 5e-3, 0, 0]])


    dir_path = os.path.dirname(os.path.realpath(__file__))
    parent_dir = Path(dir_path).parent.parent.absolute()
    save_dir = os.path.join(parent_dir, r'../../trained_models/oscillations/damp/')
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Initialize the theoretical vector field
    multiplier = 60 * 60 * 24  # day
    reaction = vector_field.OscillatingAminocatalysis(k_scale=0.0, multiplier=multiplier)

    ts_train, ts_val, xs_train, xs_val = oscillations_preprocessing(data_dampened,
                                                                         reaction,
                                                                         multiplier,
                                                                         config,
                                                                         delimiter='\t',
                                                                         scale=0.001)

    flow_train = jnp.repeat(flow_dampened, config['train_size'], axis=0)
    flow_val = jnp.repeat(flow_dampened, config['val_size'], axis=0)

    _, length_size, data_size = xs_train.shape

    model = UDE(
        width=config['layer_size'],
        depth=config['n_hidden_layers'],
        hidden_dimension=config['hidden_dimension'],
        recurrent=config['series_length'] == 'full',
        context_width=config['context_width'] if 'context_width' in config.keys() else 3,
        infer_k=False,
        reaction=reaction,
        key=random_key,
        solver=getattr(diffrax, config['solver'])(),
        dropout_rate=config['dropout_rate'],
        activation=activations.activation_function_builder(config['activation']),
        atol=config['atol'] if 'atol' in config.keys() else 1e-8,
        rtol=config['rtol'] if 'rtol' in config.keys() else 1e-8,
        network=config['network'], )

    timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    suffix = f"_{timestamp}"

    model = train_loop.train_loop(config=config,
                                  enable_wandb=False,
                                  length_size=length_size,
                                  key=random_key,
                                  model=model,
                                  print_every=1,
                                  record_val=True,
                                  save_dir=r'../../',
                                  suffix=suffix,
                                  ts_train=ts_train,
                                  ts_val=ts_val,
                                  xs_train=xs_train,
                                  xs_val=xs_val,
                                  flow_train=flow_train,
                                  flow_val=flow_val
                                  )

    save(os.path.join(save_dir, fr'flow_LSTM_damp{suffix}.eqx'), config, model, tuple(reaction.loc_k))

    # Set initial inputs

    # Make predictions
    ts = ts_val[0]
    x0 = xs_val[0]
    model_y = model(ts, x0, inference=True, key=jrandom.PRNGKey(100), flow_in=flow_dampened.squeeze())

    # Plot predictions
    fig, ax = plt.subplots(1, 1)
    ax.plot(ts, xs_train[0, :, :], color='tab:blue', label="Experimental data")
    ax.plot(ts, model_y[:, reaction.measured_species], color='tab:orange', label="Predictions")
    handles, labels = ax.get_legend_handles_labels()

    unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
    ax.legend(*zip(*unique))
    plt.grid()
    plt.show()

    return model


def oscillations_preprocessing(data_path: str, reaction: ReactionWrapper, multiplier: int, config: dict,
                               delimiter: str = None, scale: float = 0.002):
    """
    Get the preprocessed oscillations data that can be found at `data_path`. The preprocessed data is padded according
    to reaction.n_species and it is binned according to config['n_bins']. Binning the data makes it easier to solve the
    differential equation. A recommended number of bins is 100.

    Args:
        data_path (str): The path to the data file. The data can be downloaded at
            https://www.nature.com/articles/s41586-023-06310-2#Sec4, Source Data Fig. 3.
        delimiter (str): The delimiter to use when reading the data file. Default is None (csv).
        reaction (ReactionWrapper): The reaction that the model should be trained upon.
        multiplier (int): The multiplier to scale the temporal axis with. This multiplier is used to make it easier to
            solve the stiff chemical kinetics.
        scale (float): The noise scale to use when generating the data.
        config (dict): The config file. Should include the keys 'train_size', 'val_size' and 'n_bins'.

    Returns:
        ts_train (jnp.ndarray): The training timepoints of shape (train_size, n_bins).
        ts_val (jnp.ndarray): The validation timepoints of shape (val_size, n_bins).
        xs_train (jnp.ndarray): The training concentrations of shape (train_size, n_bins, n_species).
        xs_val (jnp.ndarray): The validation concentrations of shape (train_size, n_bins, n_species).
    """
    # Read the experimental data
    df = pd.read_csv(data_path, delimiter=delimiter)

    # Read & rescale the experimental data
    ts, xs = rescale_oscillations(df, multiplier)

    # Build synthetic datasets
    xs_train = np.random.normal(xs, scale=scale, size=(config['train_size'], *xs.shape))
    xs_val = np.random.normal(xs, scale=scale, size=(config['val_size'], *xs.shape))
    ts_train = np.repeat(ts[np.newaxis, :], config['train_size'], axis=0)
    ts_val = np.repeat(ts[np.newaxis, :], config['val_size'], axis=0)

    # Embed the recorded concentrations into a vector with the concentrations that are not measured.
    xs_train = pad_species(xs_train, reaction, xs[0, :])
    xs_val = pad_species(xs_val, reaction, xs[0, :])

    return jnp.array(ts_train), jnp.array(ts_val), jnp.array(xs_train), jnp.array(xs_val)


def normalize(x: np.ndarray) -> np.ndarray:
    """
    Normalize the array `x` between 0 and 1.
    Args:
        x (np.ndarray): A numpy array.

    Returns:
        The normalized numpy array.
    """
    return (x-np.min(x))/(np.max(x) - np.min(x))


def pad_species(xs_experimental: np.ndarray, reaction: ReactionWrapper, x0: np.ndarray) -> np.ndarray:
    """
    Make the experimental data compatible with the vector fields by zero-padding the missing species.

    Args:
        xs_experimental (np.ndarray): The concentrations of shape (n_datapoints, n_measurements, n_measured_species).
        reaction (ReactionWrapper): The reaction that the model should be trained upon.
        x0 (np.ndarray): The noiseless first measurement.

    Returns:
        xs_pad (np.ndarray): The concentrations of shape (n_datapoints, n_measurements, n_species).
    """
    idx = np.array(reaction.measured_species)
    xs_pad = np.zeros((*xs_experimental.shape[:-1], reaction.n_species))
    xs_pad[..., idx] = xs_experimental
    xs_pad[:, 0, :] = [0, 120e-3, 30e-3, 1.8, 5e-3, 0, 0]
    return xs_pad


def rescale_oscillations(df: pd.DataFrame, multiplier: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rescale the oscillations (that are measured in absorbance rates) to the ballpark of concentrational data.

    Args:
        df (pd.DataFrame): The dataframe containing the experimental data.
        multiplier (int): The multiplier to scale the temporal axis with. This multiplier is used to make it easier to
            solve the stiff chemical kinetics.

    Returns:
        xs (np.ndarray): The binned concentrations of shape (n_datapoints, n_bins, n_species).
        ts (np.ndarray): The binned timepoints of shape (n_datapoints, n_bins).
    """
    # Scale the temporal axis
    ts = df.time_seconds.to_numpy() / multiplier

    start_idx = np.argmax(df['peak_1695'].to_numpy())

    # Manually shift the absorbance data to match the concentrational data
    oscillations_1695 = (df['peak_1695'].to_numpy()) / 17.5 + 0.035  # FP
    oscillations_1641 = (df['peak_1641'].to_numpy()) / 18 + 0.008   # DBF
    oscillations_784 = (df['peak_784'].to_numpy()) / 4 + 0.05  # pipAc

    # Stack ...
    xs = np.column_stack((oscillations_1695, oscillations_1641, oscillations_784))

    # ... and slice
    xs = xs[start_idx:, :]
    ts = ts[start_idx:]

    return ts, xs


if __name__ == "__main__":
    main(config=configuration)
