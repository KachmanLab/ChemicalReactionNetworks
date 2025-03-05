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

    data_file = r"./figure_2.csv"

    dir_path = os.path.dirname(os.path.realpath(__file__))
    parent_dir = Path(dir_path).parent.parent.absolute()
    save_dir = os.path.join(parent_dir, r'trained_models/single_pulse/missing_reactions/')
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    multiplier = 60 * 60  # Hour
    reaction = vector_field.MissingAminocatalysis(k_scale=0.0, multiplier=multiplier)

    ts_train, ts_val, xs_train, xs_val = experimental.single_pulse_preprocessing(data_file, reaction, multiplier,
                                                                                 config)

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

    for sawtooth in range(2):
        model = train_loop.train_loop(config=config,
                                      enable_wandb=False,
                                      length_size=length_size,
                                      key=jrandom.PRNGKey(1),
                                      model=model,
                                      print_every=1,
                                      record_val=True,
                                      save_dir=r'../../',
                                      suffix=suffix,
                                      ts_train=ts_train,
                                      ts_val=ts_val,
                                      xs_train=xs_train,
                                      xs_val=xs_val)

    save(os.path.join(save_dir, fr'single_pulse_LSTM_missing_reactions{suffix}.eqx'), config, model,
         tuple(reaction.loc_k))


if __name__ == '__main__':
    configuration = {
        "solver": "Kvaerno5",
        "length_strategy": (1,),
        "steps_strategy": (150,),
        "lr_strategy": (6e-3,),
        "optimizer": 'adabelief',
        "batch_size": 256,
        "n_hidden_layers": 32,
        "layer_size": None,
        'activation': 'identity',
        "train_size": 1000,
        "val_size": 10,
        "dropout_rate": 0.0,
        "test_size": 10,
        "n_bins": 100,
        "network": "LSTM",
        "series_length": 'single',
        "loss": "squared_error",
        "scheduler": "lr"
    }
    train_missing_reactions(configuration)
