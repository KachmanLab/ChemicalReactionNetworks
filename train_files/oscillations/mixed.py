import os
import datetime
from pathlib import Path

import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import diffrax
import jax.random as jrandom
import numpy as np

from src.data import experimental, vector_field
from src.data.experimental import load_phase_experiments
from src.models import UDE, train_loop
from src.utils import activations
from src.models.save import save
from src.visualization import plot_functions

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

configuration = {  # Works like a charm without FFT loss
    "solver": "Kvaerno5",
    "length_strategy": (0.4, 0.6, 0.8, 1,),
    "loss_slice": ((0, 0.4), (0.3, 0.6), (0.4, 0.8), (0.6, 1)),
    "steps_strategy": (20, 20, 40, 40, 80),
    "lr_strategy": (6e-3, 6e-3, 6e-3, 6e-3, 6e-3),  # Lower LR
    "optimizer": 'adabelief',
    "batch_size": 64,
    "hidden_dimension": 16,  # 8  # 16 works well
    "n_hidden_layers": 0,
    "layer_size": 0,
    'activation': 'identity',
    "train_size": 300,
    "val_size": 10,
    "dropout_rate": 0.0,
    "test_size": 10,
    "network": "STACKEDLSTM",
    "series_length": 'single',
    "scheduler": "cosine_onecycle",
    "loss": "huber_loss",  # "loss": "squared_error"
}


def train_mixed(config: dict):
    # parameters
    np.random.seed(10)
    random_key = jrandom.PRNGKey(1)

    path = r'C:\Users\Racemuis\Documents\phd\paper_chemical_odes\Flow Oscillation Experiments'

    dir_path = os.path.dirname(os.path.realpath(__file__))
    parent_dir = Path(dir_path).parent.parent.absolute()
    save_dir = os.path.join(parent_dir, r'trained_models/oscillations/damp/')
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Initialize the theoretical vector field
    multiplier = 60 * 60 * 24  # day
    reaction = vector_field.OscillatingAminocatalysis(k_scale=0.0, multiplier=multiplier)

    ts_train, ts_val, xs_train, xs_val, flow_train, flow_val = load_phase_experiments(path,
                                                                                      reaction,
                                                                                      config['train_size'],
                                                                                      config['val_size'],
                                                                                      multiplier)

    _, length_size, data_size = xs_train.shape

    # Create model
    model = UDE(
        config['layer_size'],
        config['n_hidden_layers'],
        recurrent=config['series_length'] == 'full',
        context_width=config['context_width'] if 'context_width' in config.keys() else 3,
        infer_k=False,
        flow_in=True,
        reaction=reaction,
        key=random_key,
        solver=getattr(diffrax, config['solver'])(),
        dropout_rate=config['dropout_rate'],
        activation=activations.activation_function_builder(config['activation']),
        atol=config['atol'] if 'atol' in config.keys() else 1e-8,
        rtol=config['rtol'] if 'rtol' in config.keys() else 1e-8,
        network=config['network'],
        hidden_dimension=config['hidden_dimension'])

    timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    suffix = f"_{timestamp}"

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
                                  xs_val=xs_val,
                                  flow_train=flow_train,
                                  flow_val=flow_val
                                  )

    # Test the model performance on all experiments
    ts_train, ts_val, xs_train, xs_val, flow_train, flow_val = load_phase_experiments(path,
                                                                                      reaction,
                                                                                      config['train_size'],
                                                                                      1,
                                                                                      multiplier)

    save_dir = r'./'
    for i, (ts, xs, flow) in enumerate(zip(ts_val, xs_val, flow_val)):
        plot_functions.plot_performance(model, f"final_prediction_experiment_{i}", 1,
                                        ts[np.newaxis, :], xs[np.newaxis, :], flow[np.newaxis, :],
                                        jrandom.PRNGKey(30),
                                        save_dir,
                                        suffix)

    save(os.path.join(save_dir, fr'flow_LSTM_mix{suffix}.eqx'), config, model, tuple(reaction.loc_k))

    return model


if __name__ == '__main__':
    train_mixed(configuration)
