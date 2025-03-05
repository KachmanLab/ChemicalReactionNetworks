import os
import datetime
from pathlib import Path

import jax
import diffrax
import jax.random as jrandom
import numpy as np

from src.data import experimental, vector_field
from src.models import UDE, train_loop
from src.utils import activations
from src.models.save import save

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)


def train_missing_reactions(config: dict):
    # parameters
    np.random.seed(10)
    random_key = jrandom.PRNGKey(1)

    data_file = r"./figure_3.csv"

    dir_path = os.path.dirname(os.path.realpath(__file__))
    parent_dir = Path(dir_path).parent.parent.absolute()
    save_dir = os.path.join(parent_dir, r'trained_models/oscillations/missing_reactions/')
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Initialize the theoretical vector field
    initial_size = 0.3
    multiplier = 60 * 60 * 24  # day
    reaction = vector_field.MissingOscillatingAminocatalysis(k_scale=0.0, multiplier=multiplier)

    ts_train, ts_val, xs_train, xs_val = experimental.oscillations_preprocessing(data_file, reaction, multiplier,
                                                                                 config)

    xs_train_initial = xs_train[:, : int(initial_size * xs_train.shape[1]), :]
    ts_train_initial = ts_train[:, : int(initial_size * ts_train.shape[1])]

    _, length_size, data_size = xs_train.shape

    model = UDE(
        config['layer_size'],
        config['n_hidden_layers'],
        recurrent=config['series_length'] == 'full',
        context_width=config['context_width'] if 'context_width' in config.keys() else 3,
        infer_k=False,
        args=tuple(reaction.loc_k),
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

    # Initial training on a small temporal window (for speedup)
    model = train_loop.train_loop(config=config,
                                  enable_wandb=False,
                                  length_size=length_size,
                                  key=random_key,
                                  model=model,
                                  print_every=10,
                                  record_val=True,
                                  save_dir=r'../../',
                                  suffix=suffix,
                                  ts_train=ts_train_initial,
                                  ts_val=ts_val,
                                  xs_train=xs_train_initial,
                                  xs_val=xs_val)

    # Training on all data
    config["length_strategy"] = (0.1, 1,)
    config["steps_strategy"] = (15, 50,)
    config["lr_strategy"] = (6e-3, 6e-3,)

    model = train_loop.train_loop(config=config,
                                  enable_wandb=False,
                                  length_size=length_size,
                                  key=random_key,
                                  model=model,
                                  print_every=10,
                                  record_val=True,
                                  save_dir=r'./',
                                  suffix=suffix,
                                  ts_train=ts_train,
                                  ts_val=ts_val,
                                  xs_train=xs_train,
                                  xs_val=xs_val)

    save(os.path.join(save_dir, fr'oscillations_LSTM_missing_reactions{suffix}.eqx'), config, model,
         tuple(reaction.loc_k))


if __name__ == '__main__':
    configuration = {
        "solver": "Kvaerno5",
        "length_strategy": (0.1, 1,),
        "steps_strategy": (15, 50,),
        "lr_strategy": (6e-3, 6e-3,),
        "optimizer": 'adabelief',
        "batch_size": 64,
        "hidden_dimension": 8,
        "n_hidden_layers": 0,
        "layer_size": None,
        'activation': 'identity',
        "train_size": 1000,
        "val_size": 10,
        "dropout_rate": 0.0,
        "test_size": 10,
        "network": "STACKEDLSTM",
        "series_length": 'single',
        "scheduler": "lr",
        "loss": "squared_error"  # "squared_error"
    }
    train_missing_reactions(configuration)
