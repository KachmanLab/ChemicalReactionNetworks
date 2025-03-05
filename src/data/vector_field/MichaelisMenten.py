from typing import Tuple

import jax
import jax.numpy as jnp
from ..ReactionWrapper import ReactionWrapper


class MichaelisMenten(ReactionWrapper):
    def __init__(self, k_scale: float = 0.1, n_steps=100):
        super().__init__(k_scale=k_scale)
        self._n_k = 2
        self._loc_k = [1.5, 1.5]
        self._n_species = 2
        self._ts = jnp.linspace(0, 10, n_steps)

    def generative_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        """
        Calculate the Michaelis-Menten kinetics as a set of coupled ODEs

        Args:
            t: a timestep (not used)
            y: a tuple of the product and substrate concentration at time t (p, a)
            args: a tuple of (V_max, K_m)

        Returns:
            a jnp ndarray of  [dp/dt, da/dt]
        """
        p, a = y
        V_max, K_m = args["reaction_rates"][:self.n_k]

        # Michaelis-Menten kinetics
        d_p = (V_max * a) / (K_m + a)

        # This is a bit of a shortcut considering the backwards reaction
        d_a = -d_p

        # Return the combined changes
        d_y = jnp.array([d_p, d_a])
        return d_y

    def modelled_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        return self.generative_vector_field(t, y, args)

    def y0(self, key: jax.random.PRNGKey, loc: float = 0.05, scale: float = 0.1) -> jnp.ndarray:
        """
        Calculate the initial distribution of species concentrations.

        Args:
            key (jax.random.PRNGKey): a jax PRNGKey.
            loc (float): the mean value of the initial distribution.
            scale (float): the scale of the noise around the initial distribution.

        Returns:
            jnp.ndarray: the initial distribution of species concentrations of shape (n_species, ).
        """
        noise_scale = jax.random.multivariate_normal(key, jax.numpy.array([1]), jax.numpy.array([[scale]]),
                                                     (self.n_species,))
        p0 = loc * noise_scale
        a0 = 3.75 * noise_scale
        y0 = jnp.array([p0, a0])
        return y0
