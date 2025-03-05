"""A basic example demonstrating training a theoretically informed neural ODE on simulated concentration changes
according to the Michaelis-Menten dynamics.

Adapted from https://docs.kidger.site/diffrax/examples/neural_ode/
"""
import time
from pathlib import Path
import numpy as np

from src.models import make_step
from src.models.ODEs import UDE
from src.data import dataloader, estimate_parameters, build_dataset, vector_field

import equinox as eqx  # https://github.com/patrick-kidger/equinox
import jax.numpy as jnp
import jax.random as jrandom
import jax.config
import matplotlib.pyplot as plt
import optax  # https://github.com/deepmind/optax

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)


def MM_UDE(
        dataset_size=64,
        batch_size=32,
        lr_strategy=(3e-3, 3e-3),
        steps_strategy=(500, 500),
        length_strategy=(0.1, 1),
        width_size=64,
        depth=2,
        seed=5678,
        plot=True,
        print_every=100,
):
    key = jrandom.PRNGKey(seed)
    data_key, model_key, dropout_key, train_key, loader_key = jrandom.split(key, 5)

    # Simulate data
    reaction = vector_field.MichaelisMenten(k_scale=0.0)

    # Create a list of our prior beliefs about the reaction rates [[loc_k1, scale_k1], [loc_k2, scale_k2], ...]
    k_prior = list(zip(reaction.loc_k, [reaction.k_scale] * len(reaction.loc_k)))

    # Build the dataset
    ts, xs, ys = build_dataset(dataset_size, reaction, k_prior, key=data_key, seed=42)
    _, length_size, data_size = ys.shape

    # Estimate the parameters V_max and K_m
    x0 = np.array([1, 1])  # Estimates for (V_max, K_m)
    y0 = jnp.array([0.1, 3.5])  # Estimates for (p, a)
    args = tuple(estimate_parameters(ys, x0=x0, y0=y0, ts=ts, vector_field=reaction.modelled_vector_field))

    # Create a UDE (neural ODE with theoretical component) with the Michaelis-Menten dynamics
    model = UDE(data_size, width_size, depth, key=model_key, function=reaction.modelled_vector_field, args=args)

    for lr, steps, length in zip(lr_strategy, steps_strategy, length_strategy):
        optim = optax.adabelief(lr)
        opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

        # constrain the number of training samples to avoid getting trapped in a local minimum
        _ts = ts[:, : int(length_size * length)]
        _ys = ys[:, : int(length_size * length)]
        for step, (ti, yi,) in zip(range(steps), dataloader((_ts, _ys,), batch_size, key=loader_key)):
            key, train_key = jrandom.split(train_key, 2)
            start = time.time()
            loss, model, opt_state = make_step(ti, yi, model, opt_state, optim, key)
            end = time.time()
            if (step % print_every) == 0 or step == steps - 1:
                print(f"Step: {step}, Loss: {loss}, Computation time: {end - start}")

    # Plot the results
    if plot:
        plt.plot(ts[0, :], ys[0, :, 0], c="dodgerblue", label="Real")
        model_y = model(ts[0, :], ys[0, 0], key=model_key, inference=True)
        plt.plot(ts[0, :], model_y[:, 0], c="crimson", label="Model")
        plt.xlabel("Time")
        plt.ylabel("Concentration of the product $p$")
        plt.legend()
        plt.tight_layout()
        plt.savefig("./figures/neural_ude.pdf")
        plt.show()

    return ts, ys, model


if __name__ == "__main__":
    Path("./examples/figures").mkdir(parents=True, exist_ok=True)
    MM_UDE()
