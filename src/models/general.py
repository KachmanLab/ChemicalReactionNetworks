import typing

import diffrax
import numpy as np

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from jaxtyping import Array

from ..utils.FFT import FFT_spectrum
from .ODEs import UDE, BaseODE, SingularNODE
from ..data import ReactionWrapper


def concatenate_data(yi, flow):
    blow_flow = jnp.repeat(flow[:, jnp.newaxis, :], yi.shape[1], axis=1)
    return jnp.append(yi, blow_flow, axis=-1)


@eqx.filter_value_and_grad
def grad_loss(model, ti, yi, key: jax.random.PRNGKey, inference: bool = False, loss: str = 'squared_error',
              args: jnp.ndarray = None, loss_slice: np.ndarray = np.array([0.0, 1.0])):
    """
    Compute the loss (MSE) of the model.

    Args:
        model: The fitted model
        ti: The timesteps datapoints x timepoints
        yi: The data outcomes datapoints x timepoints x species
        key: The jax random key for dropout in the model
        inference: true if the model is in inference mode (no dropout applied).
        loss: The loss function to use. Default: MSE loss.
        args: The arguments to pass on to `model` datapoints x tuple.
        loss_slice: the temporal slice to calculate the loss over.
                Provide the slice as the fraction of the total length.

    Returns:
        The MSE and the gradients of the MSE (the latter due to the @eqx.filter_value_and_grad decorator)
    """
    keys = jax.random.split(key, yi.shape[0])
    if args is None:
        y_pred = jax.vmap(lambda _ti, _yi, _key: model(_ti, _yi, _key, inference=inference),
                          in_axes=(0, 0, 0))(ti, yi[:, :, :], keys)
    else:
        y_pred = jax.vmap(lambda _ti, _yi, _key, _args: model(_ti, _yi, _key, inference=inference, flow_in=_args),
                          in_axes=(0, 0, 0, 0))(ti, yi[:, :, :], keys, args)

    # Select the species that are in the data to calculate the loss (not all concentrations are recorded)
    index = get_index(model)
    y_select = mask_slice(y_pred[..., index], *loss_slice)
    yi = mask_slice(yi[..., index], *loss_slice)

    loss_FFT = jax.vmap(lambda predictions, targets: FFT_loss(predictions, targets), in_axes=(0, 0,))(y_select, yi)
    loss_FFT = jnp.sum(loss_FFT, axis=-1)  # Currently not used

    loss_fn = getattr(optax, loss)

    return loss_fn(y_select, yi).mean()  # + 1e-7 * loss_FFT.mean()


def get_index(model: typing.Union[UDE, SingularNODE]) -> typing.Union[int, Array]:
    """
    Get the index of the species that is fitted by `model`.
    Args:
        model (Union[UDE, SingularNODE]): A model object.

    Returns:
        Union[int, Array]: The index of the species that is fitted by the model.
    """
    if model.species_index is None:
        return model.reaction.measured_species
    else:
        return model.reaction.measured_species[model.species_index]


def mask_slice(x: Array, lower: float, upper: float):
    """
    Set everything outside the slice [`lower`, `upper`] to 0. Only applied with respect to the first (middle) axis of
    `x`.

    Args:
        x (Array): A three-dimensional array.
        lower (float): The lower bound of the mask. Expressed as a fraction of the length of the first dimension of x.
        upper (float): The upper bound of the mask. Expressed as a fraction of the length of the first dimension of x.

    Returns:
        Array: A copy of `x` where everything outside [`lower`, `upper`] is set to 0.
    """
    # Expand the shape of predictions of single species
    # from (n_datapoints, n_timepoints) to (n_datapoints, n_timepoints, 1)
    if len(x.shape) < 3:
        x = x[..., np.newaxis]

    # Map the slice to temporal integer indices
    lower = jnp.floor(x.shape[1] * lower)
    upper = jnp.ceil(x.shape[1] * upper)

    # Create mask
    mask = jnp.logical_and(jnp.arange(x.shape[1]) >= lower, jnp.arange(x.shape[1]) < upper)

    # Manually broadcast the mask to match the shape of the input data
    mask = mask[np.newaxis, :, np.newaxis]
    mask = jnp.repeat(mask, x.shape[0], axis=0)
    mask = jnp.repeat(mask, x.shape[-1], axis=-1)

    return jnp.where(mask, x, 0)


def FFT_loss(predictions: jnp.ndarray, targets: jnp.ndarray, sampling_frequency: float = 1 / 60) -> Array:
    """
    Calculate the KL-loss based on the FFT spectrum of the `predictions` and `targets`. To calculate the KL-divergence,
    the frequency bins that are not found within the signal are set to 1 before calculating the logarithm.

    Args:
        predictions (np.ndarray): The time series of the predictions.
        targets (np.ndarray): The time series of the targets.
        sampling_frequency (float): The sampling frequency of the signal. Default: 1 / 60 Hz (one sample per minute).

    Returns:
        The huber loss based on the FFT period of the `predictions` and the `targets`.
    """
    pred_sp = jnp.fft.fft(predictions)
    target_sp = jnp.fft.fft(targets)

    # Calculate the KL divergence of the real part of the spectrum
    real_KL = Kullback_Leibler(pred_sp.real / predictions.shape[0], target_sp.real / targets.shape[0])

    # Calculate the KL divergence of the imaginary part of the spectrum
    imag_KL = Kullback_Leibler(pred_sp.imag, target_sp.imag)

    return (real_KL + imag_KL) / 2


def Kullback_Leibler(x: jnp.ndarray, y: jnp.ndarray):
    """
    Calculate the KL-divergence between the predictions `x` and targets `y`. This function normalizes the input and
    removes all occurrences of 0.

    Args:
        x (jnp.ndarray): The inputs.
        y (jnp.ndarray): The targets.

    Returns:

    """
    assert x.shape == y.shape, f"Inputs and targets should have the same shape, found {x.shape} and {y.shape}."
    # Normalize the distributions (KL compares probability distributions)
    # x = x / jnp.sum(x)
    # y = y / jnp.sum(y)

    # Set the zero-values to 1 for the calculation of the logarithm
    x = jnp.where(x <= 0, 1, x).astype(dtype=jnp.float64)
    y = jnp.where(y <= 0, 1, y).astype(dtype=jnp.float64)

    return optax.kl_divergence(jnp.log(x), y)


@eqx.filter_jit
def make_step(ti: jnp.ndarray, yi: jnp.ndarray, model: BaseODE, opt_state, optim,
              key: jax.random.PRNGKey, loss: str, loss_slice: np.ndarray = np.array([0.0, 1.0]), *,
              args: jnp.ndarray, ):
    """
    Make an update step of the model.

    Args:
        model: The fitted model
        ti: The timesteps
        yi: The data outcomes
        optim: an Optax optimizer
        opt_state: The state of the optimizer optim
        key: The jax random key for dropout in the model
        loss: The loss function to use.
        args: The arguments to pass on to `model`.
        loss_slice: the temporal slice to calculate the loss over.
                Provide the slice as the fraction of the total length.

    Returns
        none
    """
    loss, grads = grad_loss(model, ti, yi, key, inference=False, loss=loss, args=args, loss_slice=loss_slice)
    params = eqx.filter(model, eqx.is_inexact_array)
    updates, opt_state = optim.update(grads, opt_state, params)
    model = eqx.apply_updates(model, updates)
    return loss, model, opt_state


def nn_contribution(ts: jnp.ndarray, y_pred: jnp.ndarray, model: UDE, n_k: int, split_output: bool,
                    reaction: ReactionWrapper, key: jax.random.PRNGKey) -> typing.Tuple[np.ndarray, np.ndarray]:
    """
    Calculate the contribution of the neural network from the `model` at each time point.

    Args:
        ts (jnp.ndarray): An array of time points of shape (n_steps, ).
        y_pred (y_pred): The concentrations predicted by the model of shape (n_steps, n_species).
        model (UDE): The model.
        n_k (int): the number of reaction rates that regulate the reaction.
        split_output (bool): True if the model both outputs the reaction rates and the concentrations.
        reaction (ReactionWrapper): The reaction that the NN is coupled with.
        key (jax.random.PRNGKey): The jax random key for dropout in the model.

    Returns:
        jnp.ndarray: The predictions by the neural network of the model at each timestep (shape: (n_steps, n_species))
    """
    model_out = np.zeros((y_pred.shape[0], len(reaction.measured_species)))
    nn = eqx.nn.inference_mode(model.nn, True)
    split_idx = n_k if split_output else -y_pred.shape[-1]
    args = np.array([])
    for i, time_point in enumerate(y_pred):
        key, model_key = jax.random.split(key, 2)
        if i == 0:
            # model_out[i, :] = nn(ts[np.newaxis, i], y_pred[np.newaxis, i, reaction.measured_species],
            #                      args={"PRNGKey": model_key})[:-split_idx]
            model_out[i, :] = nn(ts[np.newaxis, i], y_pred[i, reaction.measured_species],
                                 args={"PRNGKey": model_key})[:-split_idx]
        else:
            idx = max(i - 1, 1)
            total = nn(model.nn_wrap(ts[:idx]), model.nn_wrap(y_pred[:idx, reaction.measured_species]),
                       args={"PRNGKey": model_key})
            model_out[i, :] = total[:-split_idx]
            args = total[-split_idx:]

    return model_out, args


def solve_neural_ODE(ts: jnp.ndarray, ys: jnp.ndarray, model: UDE, solver, rtol: float, atol: float, *,
                     key: jax.random.PRNGKey) -> jnp.ndarray:
    nn = eqx.nn.inference_mode(model.nn, True)
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(nn),
        solver,
        t0=ts[0, 0],
        t1=ts[0, -1],
        dt0=ts[0, 1] - ts[0, 0],
        y0=ys[0, 0, :],
        args=[key],
        stepsize_controller=diffrax.PIDController(rtol, atol),
        saveat=diffrax.SaveAt(ts=ts[0]),
        max_steps=16 ** 4,
        throw=True
    )
    return solution.ys
