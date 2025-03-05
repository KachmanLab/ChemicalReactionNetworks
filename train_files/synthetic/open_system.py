import datetime
from pathlib import Path

from src.utils.synthetic_train import train
from src.data import vector_field

import jax.config

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)


def missing_dynamics(config=None):
    timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

    # Data parameters, model a reaction where 0.2 a.u. of species B (index 1) enter the system
    reaction = vector_field.BottleNeck(k_scale=0.1, open_index=1, flux=0.2)

    # Noise parameters
    noise_dict = {'noise_type': "Poisson",
                  'noise_scale': 1,
                  'time_fraction': 1.0,
                  'sample_fraction': 0.7}

    # Run training loop
    _ = train(config, reaction, noise_dict, enable_wandb=False, print_every=100, save_dir="./examples/figures/",
              suffix=f"_open_system_{timestamp}", infer_rates=False)


if __name__ == "__main__":
    Path("./examples/figures").mkdir(parents=True, exist_ok=True)
    single_run_config = {
        "solver": "Tsit5",
        "length_strategy": (1,),
        "steps_strategy": (400,),
        "lr_strategy": (3e-3,),
        "optimizer": 'adabelief',
        "batch_size": 32,
        "n_hidden_layers": 64,
        "layer_size": None,
        'activation': 'identity',
        "train_size": 100,
        "val_size": 10,
        "dropout_rate": 0.0,
        "test_size": 10,
        "network": "LSTM",
        "series_length": 'single',
        "context_width": 1,
        "loss": "squared_error",
    }
    missing_dynamics(single_run_config)
