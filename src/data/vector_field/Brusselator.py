from typing import Tuple

import jax
import jax.numpy as jnp
from ..ReactionWrapper import ReactionWrapper


class Brusselator(ReactionWrapper):
    def __init__(self, a: float = 1, b: float = 3, k_scale: float = 0.1, missing_dynamics: bool = False,
                 additional_dynamics: bool = False, n_steps: int = 300):  # 100
        """
        Models the Brusselator reaction. The Brusselator is stable for b = a + 1.

        Args:
            a: The concentration of species a.
            b: The concentration of species b.
            k_scale: The standard deviation that is used to draw reaction rates with.
            missing_dynamics: True if the modelled reaction should be incomplete compared to the generative reaction.
            additional_dynamics: True if the modelled reaction should be more complex compared to the generative
                reaction.
            n_steps: the number of timesteps to simulate.

        """
        super().__init__(k_scale)
        self.a = a
        self.b = b
        self._n_species = 2
        self._n_k = 4
        self._loc_k = [1, 1, 1, 1]  # [1e-2] * self.n_k
        self._ts = jnp.linspace(1, 30, n_steps)
        self.missing_dynamics = missing_dynamics
        self.additional_dynamics = additional_dynamics

    def generative_vector_field(self, t: float, y: Tuple, args: dict):
        """
        Calculate the concentrations of the chemical species X and Y using coupled ODEs.Corresponding to the Brusselator
        limit cycle. (https://en.wikipedia.org/wiki/Brusselator#/media/File:Bruesselator.svg)
        The corresponding reactions are:

        A -> X
        2X + Y -> 3X
        B + X -> Y + D
        X -> E

        A and B are in vast excess and can thus be modeled at a constant concentration.

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations (A, B, C, D) at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates ($k_1$, $k_2$, $k_3$).

        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the three species.
        """

        cx, cy = y
        k1, k2, k3, k4 = args["reaction_rates"][:self.n_k]

        dcx_dt = k1 * self.a + k2 * (cx ** 2) * cy - k3 * self.b * cx - k4 * cx
        dcy_dt = k3 * self.b * cx - k2 * (cx ** 2) * cy

        # Return the combined changes
        d_y = jnp.array([dcx_dt, dcy_dt])
        return d_y

    def modelled_vector_field(self, t: float, y: Tuple, args: dict):
        """
        Calculate the change in reaction rates according to the (mis specified) Brusselator reaction.
        If self.missing_dynamics is True, the reaction X->E is not modelled.
        If self.additional_dynamics is True, the extra reaction X + Y -> D with rate k=1 is modelled.

        The reactions corresponding to the original Brusselator are:

        A -> X
        2X + Y -> 3X
        B + X -> Y + D
        X -> E

        A and B are in vast excess and can thus be modeled at a constant concentration.

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations (A, B, C, D) at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates ($k_1$, $k_2$, $k_3$, ...).

        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the three species.
        """
        cx, cy = y
        k1, k2, k3, k4 = args["reaction_rates"][:self.n_k]
        if self.missing_dynamics:
            dcx_dt = k1 * self.a + k2 * (cx ** 2) * cy - k3 * self.b * cx
            dcy_dt = k3 * self.b * cx - k2 * (cx ** 2) * cy

            # Return the combined changes
            d_y = jnp.array([dcx_dt, dcy_dt])
            return d_y

        elif self.additional_dynamics:
            dcx_dt = k1 * self.a + k2 * (cx ** 2) * cy - k3 * self.b * cx - k4 * cx - cx * cy
            dcy_dt = k3 * self.b * cx - k2 * (cx ** 2) * cy - cx * cy

            # Return the combined changes
            d_y = jnp.array([dcx_dt, dcy_dt])
            return d_y
        else:
            return self.generative_vector_field(t, y, args)

    def y0(self, key: jax.random.PRNGKey, loc: float = 1.0, scale: float = 0.01):
        noise_scale = jax.random.multivariate_normal(key, jax.numpy.array([1]), jax.numpy.array([[scale]]),
                                                     (self.n_species,))
        y0 = jnp.ones_like(noise_scale) * loc * noise_scale
        return y0.squeeze()

    def __str__(self):
        if self.b - self.a > 0.7:
            return "Brusselator"
        else:
            return "Decaying_Brusselator"
