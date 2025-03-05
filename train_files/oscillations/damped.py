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
from src.models import UDE, train_loop
from src.utils import activations
from src.models.save import save

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

configuration = {
    # Being able to get the individual species right suggests problems with the coupling of species
    "solver": "Kvaerno5",
    "length_strategy": (0.2, 0.4,),  # 0.6, 1),  # Add model prediction at each iteration
    "steps_strategy": (35, 35, 25, 25, 25,),
    "lr_strategy": (3e-1, 3e-1, 6e-1, 6e-1, 8e-1,),  # Even higher lr -> Bigger model, lower lr
    "optimizer": 'sgd',
    "batch_size": 64,
    "hidden_dimension": 8,
    "n_hidden_layers": 3,
    "layer_size": 32,
    'activation': 'identity',
    "train_size": 1000,
    "val_size": 10,
    "dropout_rate": 0.0,
    "test_size": 10,
    "network": "STACKEDLSTM",
    "series_length": 'single',
    "scheduler": "cosine_onecycle_schedule",  # lr
    "loss": "huber_loss"  # -> Squared error gives stable oscillations
}


def train_mixed(config: dict):
    # parameters
    np.random.seed(10)
    random_key = jrandom.PRNGKey(1)

    # data_dampened = r'./MTH_10_240_1.txt'
    # flow_dampened = jnp.array([[0, 120e-3, 30e-3, 1.8, 5e-3, 0, 0]])

    data_dampened = r'./MTH_10_243_1_g.txt'
    flow_dampened = jnp.array([[0, 100e-3, 30e-3, 1.0, 5e-3, 0, 0]])

    dir_path = os.path.dirname(os.path.realpath(__file__))
    parent_dir = Path(dir_path).parent.parent.absolute()
    save_dir = os.path.join(parent_dir, r'trained_models/oscillations/damp/')
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Initialize the theoretical vector field
    multiplier = 60 * 60 * 24  # day
    reaction = vector_field.OscillatingAminocatalysis(k_scale=0.0, multiplier=multiplier)

    ts_train, ts_val, xs_train, xs_val = experimental.oscillations_preprocessing(data_dampened,
                                                                                 reaction,
                                                                                 multiplier,
                                                                                 config,
                                                                                 delimiter='\t',
                                                                                 scale=0.001)

    plt.plot(ts_train[0], xs_train[0, :, reaction.measured_species].T)
    plt.show()

    # flow_train = jnp.repeat(flow_dampened, config['train_size'], axis=0)
    # flow_val = jnp.repeat(flow_dampened, config['val_size'], axis=0)
    #
    # _, length_size, data_size = xs_train.shape
    #
    # model = UDE(
    #     width=config['layer_size'],
    #     depth=config['n_hidden_layers'],
    #     hidden_dimension=config['hidden_dimension'],
    #     recurrent=config['series_length'] == 'full',
    #     context_width=config['context_width'] if 'context_width' in config.keys() else 3,
    #     infer_k=False,
    #     reaction=reaction,
    #     key=random_key,
    #     solver=getattr(diffrax, config['solver'])(),
    #     dropout_rate=config['dropout_rate'],
    #     activation=activations.activation_function_builder(config['activation']),
    #     atol=config['atol'] if 'atol' in config.keys() else 1e-8,
    #     rtol=config['rtol'] if 'rtol' in config.keys() else 1e-8,
    #     network=config['network'], )
    #
    # timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    # suffix = f"_{timestamp}"
    #
    # model = train_loop.train_loop(config=config,
    #                               enable_wandb=False,
    #                               length_size=length_size,
    #                               key=random_key,
    #                               model=model,
    #                               print_every=1,
    #                               record_val=True,
    #                               save_dir=r'./',
    #                               suffix=suffix,
    #                               ts_train=ts_train,
    #                               ts_val=ts_val,
    #                               xs_train=xs_train,
    #                               xs_val=xs_val,
    #                               flow_train=flow_train,
    #                               flow_val=flow_val
    #                               )
    #
    # save(os.path.join(save_dir, fr'flow_LSTM_damp{suffix}.eqx'), config, model, tuple(reaction.loc_k))
    #
    # # Set initial inputs
    #
    # # Make predictions
    # ts = ts_val[0]
    # x0 = xs_val[0]
    # model_y = model(ts, x0, inference=True, key=jrandom.PRNGKey(100), flow_in=flow_dampened.squeeze())
    #
    # # Plot predictions
    # fig, ax = plt.subplots(1, 1)
    # ax.plot(ts, xs_train[0, :, :], color='tab:blue', label="Experimental data")
    # ax.plot(ts, model_y[:, reaction.measured_species], color='tab:orange', label="Predictions")
    # handles, labels = ax.get_legend_handles_labels()
    #
    # unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
    # ax.legend(*zip(*unique))
    # plt.grid()
    # plt.show()
    #
    # return model


if __name__ == '__main__':
    train_mixed(configuration)
