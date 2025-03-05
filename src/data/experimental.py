import os
import re
import warnings
from typing import Tuple

import numpy as np
import pandas as pd

import jax
import jax.numpy as jnp
from scipy.interpolate import interp1d
from scipy.stats import binned_statistic

from src.data import ReactionWrapper

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)


def read_data(filename: str, dataset_size: int = 1, delimiter: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read the average concentrations of the training data for figure 2 into a numpy array. The data can be found here:
    https://www.nature.com/articles/s41586-023-06310-2#Sec4

    Args:
        filename (str): the path directing toward the data from figure 2.
        dataset_size (str): the number of data points in the data set.
        delimiter (str): The delimiter to use when reading the data file. Default is None (csv).

    Returns:
        A numpy array of the timepoints data.
    """
    df = pd.read_csv(filename, delimiter=delimiter)
    species = df.species.unique()

    if not df.time_round.is_monotonic_increasing:
        raise ValueError("The time points are not monotonically increasing. Please verify the data before proceeding.")

    ts = df.time_round.unique()
    data = np.concatenate([df[df.species == s]['conc_avg'].to_numpy()[np.newaxis, :] for s in species], axis=0).T

    if dataset_size > 1:
        df['conc_sd'] = df['conc_sd'].fillna(value=0)  # Fill the empty standard deviations at the start of the data

        stds = np.concatenate([df[df.species == s]['conc_sd'].to_numpy()[np.newaxis, :] for s in species], axis=0).T
        data = np.abs(np.random.normal(data, stds, (dataset_size, 200, 4)))

        ts = np.repeat(ts[np.newaxis, :], dataset_size, axis=0)

    return ts, data



def single_pulse_preprocessing(data_path: str, reaction: ReactionWrapper, multiplier: int, config: dict) -> Tuple[
    jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Get the preprocessed single-pulse data that can be found at `data_path`. The preprocessed data is padded according
    to reaction.n_species and it is binned according to config['n_bins']. Binning the data makes it easier to solve the
    differential equation. A recommended number of bins is 100.

    Args:
        data_path (str): The path to the data file. The data can be downloaded at
            https://www.nature.com/articles/s41586-023-06310-2#Sec4, Source Data Fig. 2.
        reaction (ReactionWrapper): The reaction that the model should be trained upon.
        multiplier (int): The multiplier to scale the temporal axis with. This multiplier is used to make it easier to
            solve the stiff chemical kinetics.
        config (dict): The config file. Should include the keys 'train_size', 'val_size' and 'n_bins'.

    Returns:
        ts_train (jnp.ndarray): The training timepoints of shape (train_size, n_bins).
        ts_val (jnp.ndarray): The validation timepoints of shape (val_size, n_bins).
        xs_train (jnp.ndarray): The training concentrations of shape (train_size, n_bins, n_species).
        xs_val (jnp.ndarray): The validation concentrations of shape (train_size, n_bins, n_species).
    """
    # Draw 'train_size' data samples using the measured average and standard deviations
    ts_train, xs_train = read_data(data_path, config['train_size'])

    # Draw 'val_size' validation samples using the measured average and standard deviations
    ts_val, xs_val = read_data(data_path, config['val_size'])

    # Bin the data
    xs_train, ts_train = bin_data(xs_train, ts_train, config['n_bins'])
    xs_val, ts_val = bin_data(xs_val, ts_val, config['n_bins'])

    # Scale the data
    ts_train = ts_train / multiplier
    ts_val = ts_val / multiplier

    # Embed the recorded concentrations into a vector with the concentrations that are not measured.
    xs_train = pad_species(xs_train, reaction)
    xs_val = pad_species(xs_val, reaction)

    return jnp.array(ts_train), jnp.array(ts_val), jnp.array(xs_train), jnp.array(xs_val)


def interpolate_data(ts: np.ndarray, xs: np.ndarray, step: float = 0.001):
    ts_new = np.arange(0.01, 0.75, step)
    xs_new = np.zeros((ts_new.shape[0], xs.shape[-1]))

    for dim in range(xs.shape[-1]):
        f = interp1d(ts, xs[:, dim])
        xs_new[:, dim] = f(ts_new)
    return ts_new, xs_new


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
    xs_train = pad_species(xs_train, reaction)
    xs_val = pad_species(xs_val, reaction)

    return jnp.array(ts_train), jnp.array(ts_val), jnp.array(xs_train), jnp.array(xs_val)


def bootstrap_data(data_path: str, reaction: ReactionWrapper, multiplier: int, config: dict,
                   delimiter: str = None, scale: float = 0.002, interpolate: bool = True):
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

    # Interpolate data
    if interpolate:
        ts, xs = interpolate_data(ts, xs)
    else:
        ts = ts[:2000]
        xs = xs[:2000]

    # Extract initial measurement
    y0 = xs[0, :]

    # Build synthetic datasets by bootstrapping the data
    xs_train = np.random.normal(xs, scale=scale, size=(config['train_size'], *xs.shape))
    xs_val = np.random.normal(xs, scale=scale, size=(config['val_size'], *xs.shape))
    ts_train = np.repeat(ts[np.newaxis, :], config['train_size'], axis=0)
    ts_val = np.repeat(ts[np.newaxis, :], config['val_size'], axis=0)

    # Embed the recorded concentrations into a vector with the concentrations that are not measured
    xs_train = pad_species(xs_train, reaction)  # , y0)
    xs_val = pad_species(xs_val, reaction)  # , y0)

    return jnp.array(ts_train), jnp.array(ts_val), jnp.array(xs_train), jnp.array(xs_val)


def pad_species(xs_experimental: np.ndarray, reaction: ReactionWrapper, y0: np.ndarray = None) -> np.ndarray:
    """
    Make the experimental data compatible with the vector fields by zero-padding the missing species.

    Args:
        xs_experimental (np.ndarray): The concentrations of shape (n_datapoints, n_measurements, n_measured_species).
        reaction (ReactionWrapper): The reaction that the model should be trained upon.

    Returns:
        xs_pad (np.ndarray): The concentrations of shape (n_datapoints, n_measurements, n_species).
    """
    idx = np.array(reaction.measured_species)
    xs_pad = np.zeros((*xs_experimental.shape[:-1], reaction.n_species))
    xs_pad[..., idx] = xs_experimental
    if y0 is None:
        xs_pad[:, 0, :] = reaction.y0()
    else:
        y0_pad = np.zeros(reaction.n_species)
        y0_pad[idx] = y0
        xs_pad[:, 0, :] = y0_pad
    return xs_pad


def bin_data(xs: np.ndarray, ts: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bin the data in `n_bins`.

    Args:
        xs (np.ndarray): The concentrations of shape (n_datapoints, n_measurements, n_species).
        ts (np.ndarray): The timepoints of shape (n_datapoints, n_measurements).
        n_bins (int): The number of bins.

    Returns:
        xs_train (np.ndarray): The binned concentrations of shape (n_datapoints, n_bins, n_species).
        ts_train (np.ndarray): The binned timepoints of shape (n_datapoints, n_bins).
    """
    x_bin = np.zeros((xs.shape[0], n_bins, xs.shape[-1]))
    ts_bin = np.zeros((ts.shape[0], n_bins))

    for i, (x, t) in enumerate(zip(xs, ts)):
        for s in range(x.shape[1]):
            x_bin[i, :, s], edges, _ = binned_statistic(t, x[:, s], bins=n_bins)
            ts_bin[i, :] = [(edges[i] + edges[i + 1]) / 2 for i in range(edges.shape[-1] - 1)]

    return x_bin, ts_bin


# def rescale_oscillations(df: pd.DataFrame, multiplier: int) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     Rescale the oscillations (that are measured in absorbance rates) to the ballpark of concentrational data.
#
#     Args:
#         df (pd.DataFrame): The dataframe containing the experimental data.
#         multiplier (int): The multiplier to scale the temporal axis with. This multiplier is used to make it easier to
#             solve the stiff chemical kinetics.
#
#     Returns:
#         xs (np.ndarray): The binned concentrations of shape (n_datapoints, n_bins, n_species).
#         ts (np.ndarray): The binned timepoints of shape (n_datapoints, n_bins).
#     """
#     # Scale the temporal axis
#     ts = df.time_seconds.to_numpy() / multiplier
#
#     # Remove the noisy initial measurements from the data
#     try:
#         start_idx_1695 = np.where(df['peak_1695'].to_numpy() > 1)[0][0]
#         start_idx_1641 = np.where(df['peak_1641'].to_numpy() < 0)[0][0]
#         start_idx_784 = np.where(df['peak_784'].to_numpy() < -0.2)[0][0]
#     except IndexError:  # Manual start indices for experiments points that do not have distinctive peaks.
#         start_idx_1695 = 0  # 12
#         start_idx_1641 = 0
#         start_idx_784 = 0
#
#     # Manually shift the absorbance data to match the concentrational data
#     oscillations_1695 = (df['peak_1695'].to_numpy()[start_idx_1695:] + 0.55) / 17.5  # FP
#     oscillations_1641 = (df['peak_1641'].to_numpy()[start_idx_1641:] + 0.1) / 15  # DBF
#     oscillations_784 = (df['peak_784'].to_numpy()[start_idx_784:] + 0.2) / 3.9  # pipAc
#
#     # Stack and slice
#     xs = np.column_stack((oscillations_1695, oscillations_1641, oscillations_784))
#     ts = ts[start_idx_1695:]
#     return ts, xs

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

    # Remove the noisy initial measurements from the data
    try:
        start_idx_1695 = np.where(df['peak_1695'].to_numpy() > 1)[0][0]
        start_idx_1641 = np.where(df['peak_1641'].to_numpy() < 0)[0][0]
        start_idx_784 = np.where(df['peak_784'].to_numpy() < -0.2)[0][0]
    except IndexError:
        start_idx_1695 = 0
        start_idx_1641 = 0
        start_idx_784 = 0

    # Manually shift the absorbance data to match the concentrational data
    oscillations_1695 = (df['peak_1695'].to_numpy()[start_idx_1695:] + 0.55) / 17.5  # FP
    oscillations_1641 = (df['peak_1641'].to_numpy()[start_idx_1641:] + 0.1) / 15  # DBF
    oscillations_784 = (df['peak_784'].to_numpy()[start_idx_784:] + 0.2) / 3.9  # pipAc

    # Stack and slice
    xs = np.column_stack((oscillations_1695, oscillations_1641, oscillations_784))
    ts = ts[start_idx_1695:]
    return ts, xs


def load_phase_experiments(path: str, reaction: ReactionWrapper, train_size: int, val_size: int, multiplier: int,
                           scale: float = 0.001):
    """
    Load the data recorded with the flow experiments by M. ter Harmsel et al. If the train and validation size are
    larger than 1, the data are bootstrapped using a Gaussian distribution with `scale`.

    Args:
        path (str): The path to the folder "Flow Oscillation Experiments" - retrievable from
            https://www.nature.com/articles/s41586-023-06310-2#Sec3
        reaction (ReactionWrapper): The vector field associated with the experiment.
        train_size (int): The number of training samples.
        val_size (int): The number of validation samples
        scale (float): The scale parameter used for bootstrapping (not used if train_size and val_size are 1)
        multiplier (int): The multiplier to scale the temporal axis with. This multiplier is used to make it easier to
            solve the stiff chemical kinetics.

    Returns:
        ts_train, ts_val, xs_train, xs_val, flow_train, flow_val
    """
    # Extract the experimental folders from the root
    experiments = [f.path for f in os.scandir(path) if f.is_dir()]

    # Create experimental placeholders
    ts_train = []
    ts_val = []

    xs_train = []
    xs_val = []

    flow_train = []
    flow_val = []

    for i, exp in enumerate(experiments):
        data_files = [f.path for f in os.scandir(exp) if str(f.path).endswith('.txt')]
        df_txt = data_files[0]

        # if "MTH_10_228_10" in df_txt or "MTH_10_240_1" in df_txt or "MTH_10_243_1" in df_txt or "MTH_10_238_1" in df_txt:
        # if "MTH_10_242_1" in df_txt or "MTH_10_240_1" in df_txt or "MTH_10_228_10" in df_txt:
        if True:  # Include all data points

            if len(data_files) != 1:
                warnings.warn(f"Found more than one data file for experiment {exp}.", category=ResourceWarning)

            ts_tr, ts_v, xs_tr, xs_v, flow = parse_and_bootstrap_data(df_txt,
                                                                      reaction,
                                                                      multiplier,
                                                                      train_size,
                                                                      val_size,
                                                                      True,
                                                                      scale)
            ts_train.append(ts_tr)
            ts_val.append(ts_v)

            xs_train.append(xs_tr)
            xs_val.append(xs_v)

            flow_train.append(np.repeat(flow[np.newaxis, :], train_size, axis=0))
            flow_val.append(np.repeat(flow[np.newaxis, :], val_size, axis=0))

    ts_train = np.vstack(ts_train)
    ts_val = np.vstack(ts_val)
    xs_train = np.vstack(xs_train)
    xs_val = np.vstack(xs_val)
    flow_train = np.vstack(flow_train).squeeze()
    flow_val = np.vstack(flow_val).squeeze()

    return ts_train, ts_val, xs_train, xs_val, flow_train, flow_val


def parse_and_bootstrap_data(path: str, reaction: ReactionWrapper, multiplier: int, train_size: int, val_size: int,
                             interpolate: bool, scale: float):
    """
    Parse and bootstrap the data.

    Args:
        path (str): The path to the folder "Flow Oscillation Experiments" - retrievable from
            https://www.nature.com/articles/s41586-023-06310-2#Sec3
        reaction (ReactionWrapper): The vector field associated with the experiment.
        multiplier (int): The multiplier to scale the temporal axis with. This multiplier is used to make it easier to
            solve the stiff chemical kinetics.
        train_size (int): The number of training samples.
        val_size (int): The number of validation samples
        interpolate (bool): True if the data needs to be interpolated to match the differing experiment times.
        scale (float): The scale parameter used for bootstrapping (not used if train_size and val_size are 1)

    Returns:
        ts_train, ts_val, xs_train, xs_val, flow
    """
    flow = parse_data(path)
    ts_train, ts_val, xs_train, xs_val = bootstrap_data(path,
                                                        reaction,
                                                        multiplier,
                                                        {'train_size': train_size, 'val_size': val_size},
                                                        delimiter='\t',
                                                        scale=scale,
                                                        interpolate=interpolate)

    return ts_train, ts_val, xs_train, xs_val, flow


def parse_data(path):
    concentration_FP = re.findall(r'(\d+) mM FP', path)
    concentration_PhOAc = re.findall(r'(\d*.\d+) M PhOAc', path)
    concentration_FP = float(concentration_FP[0]) / 1000
    concentration_PhOAc = float(concentration_PhOAc[0])

    flow = jnp.array([[0, concentration_FP, 30e-3, concentration_PhOAc, 0, 0, 0]])

    return flow
