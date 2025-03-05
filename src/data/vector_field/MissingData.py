from typing import Tuple

import jax.numpy as jnp
from ..ReactionWrapper import ReactionWrapper


class MissingData(ReactionWrapper):
    def __init__(self, k_scale: float = 0.1):
        super().__init__(k_scale)
        self._n_species = 5  # 4
        self._n_k = 3
        self._loc_k = [1.5, 2, 1]
        self._ts = jnp.linspace(1, 10, 100)

    def generative_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        """
        Calculate the concentrations of the chemical species A, B and C using coupled ODEs.
        The corresponding reactions are:
        A ->^k1 B + C
        B ->^k2 D
        C ->^k3 D

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations (A, B, C, D) at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates ($k_1$, $k_2$, $k_3$).

        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the three species.
        """
        a, b, c, d, e = y
        k1, k2, k3 = args["reaction_rates"][:self.n_k]

        da_dt = -k1 * a
        db_dt = k1 * a - k2 * b
        dc_dt = k1 * a - k3 * c
        dd_dt = k2 * b + k3 * c

        # Return the combined changes
        d_y = jnp.array([da_dt, db_dt, dc_dt, dd_dt, 0])
        return d_y

    def modelled_vector_field(self, t: float, y: Tuple, args: dict):
        """
        Calculate the concentrations of the chemical species A, B and C using coupled ODEs.
        The corresponding reactions are:
        A ->^k1 B + C
        B ->^k2 D
        C ->^k3 D (not known to the model)

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations (A, B, C, D) at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates ($k_1$, $k_2$, $k_3$).

        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the three species.
        """
        a, b, c, d, e = y
        k1, k2, _, = args["reaction_rates"][:self.n_k]

        da_dt = -k1 * a
        db_dt = k1 * a - k2 * b
        dc_dt = k1 * a
        dd_dt = k2 * b

        # Return the combined changes
        d_y = jnp.array([da_dt, db_dt, dc_dt, dd_dt, 0])
        return d_y

    @property
    def measured_species(self):
        return jnp.array([0, 1, 2, 3])
