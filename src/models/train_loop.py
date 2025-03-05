import os
import time

import numpy as np

import wandb

from src.visualization import plot_functions
from src.data import dataloader
from src.models import make_step, grad_loss, UDE, BaseODE

import optax
import jax
import jax.numpy as jnp
import jax.random as jrandom

import equinox as eqx

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)


def train_loop(config: dict, enable_wandb: bool, length_size: float, model: BaseODE, print_every: int,
               record_val: bool, save_dir: str, suffix: str, ts_train: jnp.ndarray, ts_val: jnp.ndarray,
               xs_train: jnp.ndarray, xs_val: jnp.ndarray, flow_train: jnp.ndarray = None, flow_val: jnp.ndarray = None,
               *, key: jrandom.PRNGKey) -> UDE:
    """
    Execute an inner train loop of a number of epochs that is specified in the config.

    Args:
        config (dict): A dictionary containing the model specifications.
        enable_wandb (bool): True if the results should be logged to weights and biases.
        length_size (int): The number of time points per time series.
        model (eqx.Module): The model to train.
        print_every (int): Print training statistics at every `print_every` runs.
        record_val (bool): True if the validation loss should be calculated at each epoch.
        save_dir (str): The path to the directory wherein the figures are saved.
        suffix (str): The suffix of the generated figures.
        ts_train (jnp.ndarray): The training timepoints.
        ts_val (jnp.ndarray): The validation timepoints.
        xs_train (jnp.ndarray): The training concentrations.
        xs_val (jnp.ndarray): The validation concentrations.
        key (jrandom.PRNGKey): The random key.

    Returns:
        eqx.Module: the trained model.
    """
    train_key, loader_key, val_key = jrandom.split(key, 3)
    for phase, (lr, steps, length) in enumerate(
            zip(config['lr_strategy'], config['steps_strategy'], config['length_strategy'])):

        if 'scheduler' in config.keys() and config['scheduler'] == 'cosine_onecycle_schedule':
            scheduler = optax.cosine_onecycle_schedule(transition_steps=steps, peak_value=lr, pct_start=0.2)

        elif 'scheduler' in config.keys() and config['scheduler'] == 'cosine_decay_schedule':
            scheduler = optax.cosine_decay_schedule(lr, decay_steps=steps)
        else:
            scheduler = lr

        optim = getattr(optax, config['optimizer'])(scheduler)
        opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

        loss_slice = config['loss_slice'][phase] if 'loss_slice' in config.keys() else np.array([0, 1])

        # Constrain the number of training samples to avoid getting trapped in a local minimum
        _ts = ts_train[:, : int(length_size * length)]
        _xs = xs_train[:, : int(length_size * length)]

        _ts_val = ts_val[:, : int(length_size * length)]
        _xs_val = xs_val[:, : int(length_size * length)]

        # Include the flow in the training process if provided
        loader_tup = (_ts, _xs) if flow_train is None else (_ts, _xs, flow_train)

        train_losses = np.zeros(steps)
        val_losses = np.zeros(steps)

        # Loop over the batches
        for epoch, data in zip(range(steps), dataloader(loader_tup, config['batch_size'], key=loader_key)):
            if flow_train is None:
                ti, xi = data
                flowi = None
            else:
                ti, xi, flowi = data

            train_key, step_key, val_key = jax.random.split(train_key, 3)

            start = time.time()
            train_loss, model, opt_state = make_step(ti, xi, model, opt_state, optim, key=step_key,
                                                     loss=config['loss'], args=flowi, loss_slice=loss_slice)
            end = time.time()

            if record_val:
                v_start = time.time()
                val_loss, _ = grad_loss(model, _ts_val, _xs_val, key=val_key, inference=True, loss=config['loss'],
                                        args=flow_val)
                v_end = time.time()
                v_diff = v_end - v_start

            else:
                val_loss = 0
                v_diff = 0

            if enable_wandb:
                wandb.log({"train_loss": train_loss, "val_loss": val_loss, })

            if print_every > 0 and ((epoch % print_every) == 0 or epoch == steps - 1):
                print(
                    f"Batch: {epoch}, Loss: {train_loss}, Computation time: {end - start},"
                    f" Validation time: {v_diff}"
                )

            train_losses[epoch] = train_loss
            val_losses[epoch] = val_loss

        # plot the loss and performance
        if not enable_wandb:
            os.makedirs(save_dir + "training_results" + suffix, exist_ok=True)
            plot_functions.plot_loss(save_dir + "training_results" + suffix + f"/losses_phase_{phase}" + ".pdf",
                                     train_losses, val_losses)

            plot_functions.plot_performance(model, phase, length, ts_val, xs_val, flow_val, val_key, save_dir,
                                            suffix)
    return model
