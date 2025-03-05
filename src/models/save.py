import json
from typing import Tuple

import equinox as eqx
import diffrax
import jax.random as jrandom

from .ODEs import UDE
from ..utils import activations
from ..data import ReactionWrapper


def save(filename: str, config: dict, model: UDE, args: Tuple[float] = None):
    """
    Saves the model to an output file.

    Args:
        filename (str): the filename to save the model in. Should have the ".eqx" extension.
        config (dict): the model config.
        model (UDE): the trained universal differential equation.
        args (Tuple[float]): the estimated reaction rate coefficients k used during the network training.
            If None, it is assumed that the network is trained to infer the rates itself.

    Returns:
        None.
    """
    config['args'] = args
    with open(filename, "wb") as f:
        config_str = json.dumps(config)
        f.write((config_str + "\n").encode())
        eqx.tree_serialise_leaves(f, model.nn)


def load(filename: str, reaction: ReactionWrapper) -> UDE:
    """
    Load a UDE from a saved file.

    Args:
        filename (str): the name of the file that contains the saved model. Should have the ".eqx" extension.
        reaction (ReactionWrapper): the reaction that is modelled.

    Returns:
        The loaded model.
    """
    with (open(filename, "rb") as f):
        config = json.loads(f.readline().decode())

        out_size = reaction.n_measured_species + reaction.n_k if config['args'] is None else reaction.n_measured_species

        nn_architecture = UDE.init_network(
            activation=activations.activation_function_builder(config['activation']),
            data_size=reaction.n_measured_species,
            depth=config['n_hidden_layers'],
            dropout_rate=config['dropout_rate'],
            key=jrandom.PRNGKey(0),
            network=config['network'],
            out_size=out_size,
            width_size=config['layer_size'],
            context_width=config['context_width'] if 'context_width' in config.keys() else 3,
            hidden_dimension=config['hidden_dimension'] if 'hidden_dimension' in config.keys() else config[
                'n_hidden_layers']
                                           )

        nn_loaded = eqx.tree_deserialise_leaves(f, nn_architecture)

        model = UDE(
            config['layer_size'],
            config['n_hidden_layers'],
            recurrent=config['series_length'] == 'full',
            context_width=config['context_width'] if 'context_width' in config.keys() else 3,
            infer_k=config['args'] is None,
            reaction=reaction,
            key=jrandom.PRNGKey(0),
            solver=getattr(diffrax, config['solver'])(),
            dropout_rate=config['dropout_rate'],
            activation=activations.activation_function_builder(config['activation']),
            atol=config['atol'] if 'atol' in config.keys() else 1e-8,
            rtol=config['rtol'] if 'rtol' in config.keys() else 1e-8,
            network=config['network'],
            nn=nn_loaded,
            hidden_dimension=config['hidden_dimension'] if 'hidden_dimension' in config.keys() else config[
                'n_hidden_layers'],
        )
        return model
