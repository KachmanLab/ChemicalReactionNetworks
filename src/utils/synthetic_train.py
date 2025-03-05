from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

import wandb

from src.utils import activations
from src.visualization import plot_functions
from src.data import build_dataset, ReactionWrapper
from src.models import train_loop, nn_contribution, UDE, neural_networks

import jax.random as jrandom
import jax.numpy as jnp

import equinox as eqx
import diffrax


def train(config: dict, reaction: ReactionWrapper, noise_dict: dict, print_every: int = 100, enable_wandb: bool = False,
          save_dir: str = r"./", suffix: str = "", record_val: bool = True, infer_rates: bool = True, ) -> eqx.Module:
    """
    Run a training loop using the model specifications in config, and the noise specifications from the reaction and the
    noise_dict.

    Args:
        config (dict): A dictionary containing the model specifications.
        reaction (ReactionWrapper): A ReactionWrapper object containing the specifics of a reaction.
        noise_dict (dict): A dictionary with the noise specifications for the training data.
        print_every (int): Print training statistics at every `print_every` runs.
        enable_wandb (bool): True if the results should be logged to weights and biases.
        save_dir (str): The path to the directory wherein the figures are saved.
        suffix (str): The suffix of the generated figures.
        record_val (bool): True if the validation loss should be calculated at each epoch.
        infer_rates (bool): True if the reaction rates k should be inferred during the ODE solve. If false, the reaction
            rates are fit prior to the ODE training using scipy.minimize. infer_rates=True is only compatible with a
            MLP.

    Returns:
        UDE: A UDE model that has been fitted on `reaction`.
    """
    print("Generating data...", end="")
    key = jrandom.PRNGKey(5678)
    data_key, model_key, train_key, guess_key = jrandom.split(key, 4)

    # Introduce noisy reaction rates for the training data, but not for the test data
    k_prior_train = list(zip(reaction.loc_k, [reaction.k_scale] * len(reaction.loc_k)))
    k_prior_test = list(zip(reaction.loc_k, [0.0] * len(reaction.loc_k)))

    # Get train, test and valuation data
    train_key, val_key, test_key = jrandom.split(data_key, 3)
    ts_train, xs_train, ys_train = build_dataset(config['train_size'], reaction, k_prior_train, **noise_dict,
                                                 key=train_key, seed=42, solver=config['solver'])
    ts_val, xs_val, ys_val = build_dataset(config['val_size'], reaction, k_prior_test, key=val_key, seed=43,
                                           solver=config['solver'])
    ts_test, xs_test, ys_test = build_dataset(config['test_size'], reaction, k_prior_test, key=test_key, seed=44,
                                              solver=config['solver'])

    # Plot the data
    plot_functions.plot_datapoint(save_dir + "datapoint" + suffix + ".pdf", ts_train[0], xs_train[0], reaction.ts,
                                  ys_train[0], savefig=not enable_wandb, species=reaction.species_names)
    print(" done!")

    _, length_size, data_size = ys_train.shape

    model = UDE(
        config['layer_size'],
        config['n_hidden_layers'],
        recurrent=config['series_length'] == 'full',
        context_width=config['context_width'] if 'context_width' in config.keys() else 3,
        infer_k=infer_rates,
        # args=args,
        reaction=reaction,
        key=model_key,
        solver=getattr(diffrax, config['solver'])(),
        dropout_rate=config['dropout_rate'],
        activation=activations.activation_function_builder(config['activation']),
        atol=config['atol'] if 'atol' in config.keys() else 1e-8,
        rtol=config['rtol'] if 'rtol' in config.keys() else 1e-8,
        network=config['network'],
    )

    model = train_loop.train_loop(config=config,
                                  enable_wandb=enable_wandb,
                                  length_size=length_size,
                                  key=train_key,
                                  model=model,
                                  print_every=print_every,
                                  record_val=record_val,
                                  save_dir=save_dir,
                                  suffix=suffix,
                                  ts_train=ts_train,
                                  ts_val=ts_val,
                                  xs_train=xs_train,
                                  xs_val=xs_val)

    losses = np.zeros(ys_test.shape[0])

    Path(save_dir + f"{config['network']}_predictions/").mkdir(parents=True, exist_ok=True)
    for j in range(ys_test.shape[0]):
        test_key, key = jrandom.split(test_key, 2)
        y_pred = np.array(model(ts_test[j, :], ys_test[j, :, :], inference=True, key=key))
        pd.DataFrame(y_pred, index=np.array(ts_test[j, :])).to_csv(
            save_dir + f"/{config['network']}_predictions/" + f"predictions_{j}" + suffix + ".csv")

        losses[j] = mean_squared_error(y_true=ys_test[j, ...], y_pred=y_pred)

    print(f"average test loss {np.mean(losses)}")
    print(f"Standard deviation {np.std(losses)}")

    if enable_wandb:
        wandb.log({"average_test_loss": np.mean(losses)})

    # Plot the model performance
    model_y = model(ts_test[0, :], ys_test[0, :, :], inference=True, key=test_key)

    print("Calculating NN contribution")
    nn_y, nn_args = nn_contribution(ts=ts_test[0, :], y_pred=model_y, model=model, key=test_key, n_k=reaction.n_k,
                                    split_output=infer_rates, reaction=reaction)

    plot_functions.paper_plots(save_dir=save_dir + config['network'] + "_", suffix=suffix + ".pdf", ts=ts_test,
                               ys=ys_test,
                               ys_pred=model_y,
                               nn_y=nn_y)

    # Get the attention weights for a test data point
    if isinstance(model.nn, neural_networks.AttentiveRNN) or isinstance(model.nn, neural_networks.AttentiveLSTM):
        # mask = neural_networks.sliding_window_mask(ys_test[0, :, :].shape[0])
        mask = jnp.tril(jnp.ones((ts_test.shape[1], ts_test.shape[1])))
        attention = model.nn.attention.get_weights(query=ys_test[0, :, :], key_=ys_test[0, :, :], mask=mask)
        plot_functions.plot_attention(np.array(ts_test[0, :]), np.array(attention),
                                      save_dir + "attention" + suffix + ".pdf")

        mask = jnp.tril(jnp.ones((ts_train.shape[1], ts_train.shape[1])))
        attention = model.nn.attention.get_weights(query=xs_train[0, :, :], key_=xs_train[0, :, :], mask=mask)
        print(attention)
        plot_functions.plot_attention(np.array(ts_test[0, :]), np.array(attention),
                                      save_dir + "attention_train" + suffix + ".pdf")

    if config['network'].lower() == "MLP":
        weights_fig = plot_functions.visualize(model.nn, path=save_dir + f"model_weights{suffix}.pdf",
                                               save_fig=not enable_wandb)
        if enable_wandb:
            wandb.log({"model_weights": wandb.Image(weights_fig)})

    plt.close()

    return model
