from typing import Tuple

import jax.numpy as jnp
from ..ReactionWrapper import ReactionWrapper


class BottleNeck(ReactionWrapper):
    def __init__(self, open_index: int = -1, flux: float = 0.2, k_scale: float = 0.1):
        super().__init__(k_scale)
        self._n_k = 2
        self._loc_k = [1.5, 2]
        self._n_species = 3
        self._ts = jnp.linspace(1, 10, 100)
        self._open_index = open_index
        self._flux = flux

    def generative_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        """
        Calculate the concentrations of the chemical species A, B and C using coupled ODEs.
        The corresponding reaction is:
        A ->^k1 B ->^k2 C

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations (A, B, C, D) at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates ($k_1$, $k_2$).
        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the three species.
        """
        a, b, c = y
        k1, k2 = args["reaction_rates"][:self.n_k]

        da_dt = -k1 * a
        db_dt = k1 * a - k2 * b
        dc_dt = k2 * b

        # Combine the changes
        d_y = jnp.array([da_dt, db_dt, dc_dt])

        if 0 <= self._open_index < d_y.shape[0]:
            # Add a flux to the open species
            d_y = d_y.at[self._open_index].set(d_y[self._open_index] + self._flux)
        return d_y

    def modelled_vector_field(self, t: float, y: Tuple, args: dict):
        """
        Calculate the concentrations of the chemical species A, B and C using coupled ODEs.
        The corresponding reaction is:
        A ->^k1 B ->^k2 C

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations (A, B, C, D) at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates ($k_1$, $k_2$).
        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the three species.
        """
        a, b, c = y
        k1, k2, = args['reaction_rates'][:self._n_k]

        da_dt = -k1 * a
        db_dt = k1 * a - k2 * b
        dc_dt = k2 * b

        # Combine the changes
        d_y = jnp.array([da_dt, db_dt, dc_dt])
        return d_y

    def __str__(self):
        if self._open_index == -1:
            return "Bottleneck"
        else:
            return "Open_system"
