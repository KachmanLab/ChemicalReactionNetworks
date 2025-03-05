from typing import Tuple, Callable, Union, List

import diffrax
import numpy as np
import jax.numpy as jnp
import jax.random as jrandom

from .chemical_reaction import noise_map, get_data
from .ReactionWrapper import ReactionWrapper

from scipy.optimize import minimize

from ..utils import activations


def dataloader(arrays: Tuple, batch_size: int, *, key: jrandom.PRNGKey) -> jnp.ndarray:
    """
    Yield a randomized subset of size `batch_size` of the different curves. The random indexing subset is a random
    permutation of [1, ..., dataset_size].
    Adapted from https://docs.kidger.site/diffrax/examples/neural_ode/

    Args:
        arrays: tuple of jnp.ndarrays of shape (dataset_size, length_size, data_size)
        batch_size: the size of the minibatch. Note that batch_size <= dataset_size
        key: a random key to randomize the data

    Returns:
        a jnp.ndarray of shape (batch_size, length_size, data_size)
    """
    dataset_size = arrays[0].shape[0]
    assert all(array.shape[0] == dataset_size for array in arrays), "not all data points have the same length (dim 1)!"
    assert batch_size <= dataset_size, "the specified batch size is larger than the total dataset"

    indices = jnp.arange(dataset_size)
    while True:
        perm = jrandom.permutation(key, indices)
        (key,) = jrandom.split(key, 1)
        start = 0
        end = batch_size

        if batch_size == dataset_size:
            yield tuple(array[perm] for array in arrays)

        while end < dataset_size:
            batch_perm = perm[start:end]
            yield tuple(array[batch_perm] for array in arrays)
            start = end
            end = start + batch_size


def estimate_parameters(
        ys: jnp.ndarray, ts: jnp.ndarray, *, vector_field: Callable, x0: np.ndarray, y0: np.ndarray,
        verbose: bool = False, max_samples: int = 10, solver: str = "Tsit5", rtol: float = 1e-8, atol: float = 1e-8,
) -> Tuple:
    """
    Estimate the parameters from the vector field using the data ys.

    Args:
        ys: a jnp array of shape (dataset_size, n_steps, data_size) containing the concentrations of the product and
                    the substrate over time.
        ts: a jnp array of shape (dataset_size, n_steps, ) containing timesteps at which the concentrations are measured.
        vector_field: The vector field with which the parameters can be estimated.
        x0: the tuple (V_max, K_m)
        y0: a tuple (p, a) of an estimate of y.
        verbose: True if the optimization message should be printed.
        max_samples: The maximal number of samples used to estimate the parameters.
        solver: The string indicating the ODE solver.

    Returns:
        a numpy array of the estimated parameters
    """

    def parameter_loss(x: Tuple[float, float], ys: jnp.ndarray, ts: jnp.ndarray, y0: Tuple[float, float], solver: str,
                       rtol: float, atol: float):
        """
        Calculate the loss that is associated with the parameter x given the data `ys` and the estimate
        `y_0`.

        Args:
            x: the tuple of parameters to learn
            ys: a jnp array of shape (dataset_size, n_steps, data_size) containing the concentrations of interest
                       over time
            y0: a tuple of an estimate of y.
            solver: The string indicating the ODE solver.

        Returns:
           the between the data ys and the solved ODE that is parameterized with x and y0.
        """
        term = diffrax.ODETerm(vector_field)
        solver = getattr(diffrax, solver)()
        t0 = ts[0]
        t1 = ts[-1]
        dt0 = ts[1] - ts[0]
        saveat = diffrax.SaveAt(ts=ts)
        stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
        sol = diffrax.diffeqsolve(term, solver, t0, t1, dt0, y0, args={'reaction_rates': x}, saveat=saveat,
                                  stepsize_controller=stepsize_controller, max_steps=16 ** 4, throw=False)

        if sol.stats["num_steps"] >= sol.stats["max_steps"]:  # Ignore the equations that could not be solved
            return np.inf

        p_pred = sol.ys
        loss = jnp.mean((ys - p_pred) ** 2)

        return loss

    arguments = np.zeros(x0.shape)
    train_limit = min(ys.shape[0], max_samples)
    for y, t in zip(ys[:train_limit], ts[:train_limit]):
        res = minimize(parameter_loss, x0, args=(y, t, y0, solver, rtol, atol), method="L-BFGS-B")
        arguments += res.x

        if not res.success and verbose:
            print(
                f"Optimization of the parameters did not terminate successfully.\n\tFound: {res.x}\nin {res.nit} "
                f"iterations.")
    arguments = arguments / train_limit
    print(arguments)
    return tuple(arguments)


def zscore(
        data: jnp.ndarray, axis: Union[int, Tuple], mean: jnp.ndarray = None, std: jnp.ndarray = None
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Standardize the data to have a mean of 0 and a standard deviation of 1.

    Args:
        data: The data to standardize
        axis: The axis over which to standardize
        mean: The mean that should be used to z-score the data. If None, the mean is calculated from the data
        std: The std that should be used to z-score the data. If None, the std is calculated from the data

    Returns
        A triple containing the standardized data; the mean; and std over the specified axis
    """
    mean = jnp.mean(data, axis=axis) if mean is None else mean
    std = jnp.std(data, axis=axis) if std is None else std
    std.at[std == 0].set(1)

    z = (data - mean) / std
    return z, mean, std


def build_dataset(size: int, reaction: ReactionWrapper, k_prior: List[Tuple[float, float]],
                  noise_type: str = 'Gaussian', noise_scale: float = 0.0, time_fraction: float = 1.0,
                  sample_fraction: float = 1.0, *, seed: int, key: jrandom.PRNGKey, solver: str = "Tsit5") -> Tuple[
    jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Build a dataset with [`size`] data points according to `reaction`.

    Args:
        size (int): the number of data points.
        reaction (ReactionWrapper): an object storing the reaction dynamics.
        k_prior (List[Tuple[float, float]): the loc and scale prior beliefs of the N reaction rate coefficients
                                            (len = N, [(loc_k1, scale_k1), (loc_k2, scale_k2), ...]).
                                            If the scale = 0.0, the reaction rates will not be sampled. Instead, the
                                            loc is taken as the true rate.
        noise_type (str): the distribution with which to model the noise. Possible entries: ['Gaussian', 'Poisson'].
        noise_scale (float): the magnitude of the noise. $\sigma$ for Gaussian; $\lambda$ for Poisson.
                             If the scale = 0.0, no noise is applied.
        time_fraction (float): the temporal training cutoff.
        sample_fraction (float): the size of the subsampled dataset.
        seed (int): a seed to set the numpy processes.
        key (jrandom.PRNGKey): a key to set the jax processes.
        solver (str): The string indicating the ODE solver.

    Returns:
        Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]: a tuple containing the timesteps, noisy data and noiseless data.
    """
    train_key, noise_key = jrandom.split(key, 2)

    ts, ys, _ = get_data(size, reaction.ts, reaction.y0, k_prior,
                         vector_field=reaction.generative_vector_field, key=train_key,
                         seed=seed, solver=solver)

    # Introduce noise to the data
    xs = noise_map(jrandom.split(noise_key, (size,)), ys, noise_scale, noise_type)

    # Limit the training timesteps
    xs = xs[:, :int(np.floor(time_fraction * xs.shape[1])), :]

    # Subsample the training data
    indices = get_sample_indices(xs, int(np.floor(sample_fraction * xs.shape[1])))
    xs = jnp.array([xs[i, idx] for i, idx in enumerate(indices)])
    ts = jnp.array([ts[idx] for idx in indices])

    return ts, xs, ys


def subsample(a: Union[jnp.ndarray, np.ndarray], size: int, axis: int) -> Tuple[
    Union[jnp.ndarray, np.ndarray], np.ndarray]:
    """
    Sample sorted elements of `a` along a specified axis without replacement.

    Args:
        a (Union[jnp.ndarray, np.ndarray]): array-like to sample from.
        a (Union[jnp.ndarray, np.ndarray]): array-like to sample from with the same indices.
        size (int): output shape. If the given shape is, e.g., (m, n, k), then m * n * k samples are drawn.
        axis (int): the axis to sample along.

    Returns:
        the sampled array.
    """
    sample_indices = np.sort(np.random.choice(np.arange(0, a.shape[axis]), size, replace=False))
    return jnp.array(np.take(np.array(a), sample_indices, axis=axis)), sample_indices


def get_sample_indices(a: Union[jnp.ndarray, np.ndarray], size: int) -> jnp.ndarray:
    """
    Sample sorted elements of `a` along a specified axis without replacement.

    Args:
        a (Union[jnp.ndarray, np.ndarray]): array-like to sample from.
        size (int): output shape. If the given shape is, e.g., (m, n, k), then m * n * k samples are drawn.

    Returns:
        the sampled array.
    """
    idx = np.arange(0, a.shape[1])
    sample_indices = [np.sort(np.random.choice(idx, size, replace=False)) for _ in range(a.shape[0])]
    return jnp.array(sample_indices)
