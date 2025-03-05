from typing import List, Tuple, Callable

import numpy as np

import diffrax
import jax
import jax.numpy as jnp
import jax.random as jrandom

from ..utils import activations


def _get_data(ts: jnp.ndarray, reaction_rates: np.ndarray, vector_field: Callable, y0: Callable,
              *, key: jrandom.PRNGKey, solver: str = "Tsit5") -> jnp.ndarray:
    """
    Create data that simulates the reaction described by the `vector_field`.

    Args:
        ts (jnp.ndarray): an array of the different timesteps (increasing or decreasing) of shape (n_steps, ).
        reaction_rates (np.ndarray): an ordered array of the reaction rate coefficients ([$k_1$, $k_2$, $k_3$, ...]).
        vector_field (Callable): the vector field describing the derivatives of the process at hand.
        y0 (Callable): a function that yields the initial distribution of the species.
        key (PRNGKey): a random jax PRNGKey to generate the data.
        solver (str): The string indicating the ODE solver.

    Returns:
        jnp.ndarray: the jnp arrays of the concentrations of the three species of shape (n_steps, n_species)
    """
    y0 = y0(key)
    args = {'reaction_rates': reaction_rates}
    solver = getattr(diffrax, solver)()
    dt0 = ts[1] - ts[0]
    saveat = diffrax.SaveAt(ts=ts)
    stepsize_controller = diffrax.PIDController(rtol=1e-9, atol=1e-9)

    sol = diffrax.diffeqsolve(diffrax.ODETerm(vector_field), solver, ts[0], ts[-1], dt0, y0=y0, args=args,
                              stepsize_controller=stepsize_controller, max_steps=16 ** 5,
                              saveat=saveat, throw=True)

    return sol.ys


def get_data(
        size: int,
        ts: jnp.ndarray,
        y0: Callable,
        k_prior: List[Tuple[float, float]],
        vector_field: Callable,
        n_reps: int = 1,
        *,
        key: jrandom.PRNGKey,
        seed: int = 42,
        solver: str = "Tsit5",
) -> Tuple[jnp.ndarray, jnp.ndarray, np.ndarray]:
    """
    Create a dataset of shape (dataset_size, n_steps, data_shape,) that simulates the chemical reaction
    A ->^k1 B ->^k2 C.

    Each sample in the first dimension is initialized with different reaction rates k1 and k2. The different values for
    k1 and k2 are sampled from a Gaussian distribution based on the hyperparameters in k_prior. If the reaction rates
    are non-deterministic, a scale of 0.0 should be provided.

    Args:
        size (int): the size of the dataset (the number of tuples (k1, k2)).
        ts (jnp.ndarray): an array of time points.
        y0 (Callable): a function that yields the initial distribution of the species.
        k_prior (List[Tuple[float, float]): the loc and scale prior beliefs of the N reaction rate coefficients
                                            (len = N, [(loc_k1, scale_k1), (loc_k2, scale_k2), ...]).
                                            If the scale = 0.0, the reaction rates will not be sampled. Instead, the
                                            loc is taken as the true rate.
        vector_field (Callable): the vector field describing the derivatives of the process at hand.
        n_reps (int): the number of repeated observations that are made for a single rate tuple.
        key (PRNGKey): a random jax PRNGKey to generate the data.
        seed (int): a random numpy seed to generate tuples.
        solver (str): The string indicating the ODE solver.

    Returns:
        Tuple: A tuple (ts, [A, B, C] [(k_1, k_2)]) of the jnp arrays of the timesteps (n_steps,), the concentrations of
               the species A, B and C (dataset_size, n_steps, data_shape,) and the tuples (size, 2).
    """
    # Create a list of tuples (k1, k2)
    reaction_rates = np.zeros((size, len(k_prior)))
    for k_idx, (loc, scale) in enumerate(k_prior):
        if scale == 0:
            reaction_rates[:, k_idx] = np.repeat(np.array([loc]), size)
        else:
            np.random.seed(seed)  # reset seed to keep the tuples equal over training datasets
            reaction_rates[:, k_idx] = np.random.normal(loc=loc, scale=scale, size=size)

    # Vectorize data generation
    get_data_map = jax.vmap(
        lambda _key, _rates: _get_data(ts, _rates, vector_field, key=_key, y0=y0, solver=solver),
        in_axes=(0, 0), out_axes=0)

    # Generate data
    keys = jrandom.split(key, size * n_reps)
    data = get_data_map(keys, reaction_rates)

    return ts, data, reaction_rates


def noise_map(keys: jax.Array, data: jnp.ndarray, noise_scale: float, noise_type: str) -> jnp.ndarray:
    """
    Superimpose the data with `noise_type` noise along the second axis (axis=1).

    Args:
        keys (jrandom.PRNGKeyArray): an array of PRNG keys.
        data (jnp.ndarray): the data of shape (dataset_size, n_timepoints, data_size)
        noise_scale (float): the scale of the superimposed noise distribution, $\sigma$ if the distribution is a Gaussian,
                             $\lambda$ if the distribution is a Poisson distribution.
        noise_type (float): the noise distribution. Valid entries are ["Gaussian", "Poisson"]

    Returns:
        jnp.ndarray: The noisy data of shape (dataset_size, n_timepoints, data_size).
    """
    if noise_scale > 0:
        if noise_type.lower() == "gaussian":
            return jax.vmap(lambda _key, _data, _noise_scale:
                            gaussian_noise(_key, _data, _noise_scale),
                            in_axes=(0, 0, None), out_axes=0)(keys, data, noise_scale)
        elif noise_type.lower() == "poisson":
            return jax.vmap(lambda _key, _data, _noise_scale: shot_noise(_key, _data, _noise_scale),
                            in_axes=(0, 0, None), out_axes=0)(keys, data, noise_scale)
        else:
            print(
                f"Invalid noise_type: '{noise_type}' returning data without noise. Valid noise_type[s] are: 'Gaussian'"
                f", 'Poisson'. ")
            return data
    else:
        return data


def shot_noise(key: jrandom.PRNGKey, data: jnp.ndarray, lam: float) -> jnp.ndarray:
    """
    Helper function to vmap shot noise.

    Args:
        key (jnp.PRNGKey): A jax random key.
        data (jnp.ndarray): the data of shape (dataset_size, n_timepoints, data_size)
        lam (float): the parameter of the Poisson distribution

    Returns:
        jnp.ndarray: The noisy data of shape (dataset_size, n_timepoints, data_size).
    """
    sign_key, dist_key = jax.random.split(key)
    sign = jnp.where(jax.random.uniform(sign_key, shape=data.shape[0:]) > 0.5, 1, -1)
    return data + sign * jax.random.poisson(dist_key, lam, shape=data.shape[0:])


def gaussian_noise(key: jrandom.PRNGKey, data: jnp.ndarray, scale: float) -> jnp.ndarray:
    """
    Helper function to vmap Gaussian noise.

    Args:
        key (jnp.PRNGKey): A jax random key.
        data (jnp.ndarray): the data of shape (dataset_size, n_timepoints, data_size)
        scale (float): The scale of the Gaussian distribution

    Returns:
        jnp.ndarray: The noisy data of shape (dataset_size, n_timepoints, data_size).
    """
    return jax.random.multivariate_normal(key, data, jnp.identity(data.shape[-1]) * scale)
