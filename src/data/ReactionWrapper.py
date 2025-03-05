from typing import Tuple, List
from abc import ABC, abstractmethod

import jax.random
import jax.numpy as jnp


class ReactionWrapper(ABC):
    def __init__(self, k_scale: float = 0.1):
        """
        A wrapper wherein the specifications (number of reaction rates, number of species, initial concentrations,
        timesteps) of each reaction are stored.
        """
        self._k_scale = k_scale
        self._n_k = None
        self._n_species = None
        self._loc_k = None
        self._ts = None

    @abstractmethod
    def modelled_vector_field(self, t: float, y: Tuple, args: Tuple) -> jnp.ndarray:
        """
        The vector field used to model the data.

        Args:
            t (float): a timestep (not used).
            y (Tuple): the species concentrations at timestep t of shape (n_species, ).
            args (Tuple): the reaction rates of shape (n_k, ).

        Returns:
            jnp.ndarray: The changes in concentrations for all species involved (shape (n_species, )).
        """
        ...

    @abstractmethod
    def generative_vector_field(self, t: float, y: Tuple, args: Tuple) -> jnp.ndarray:
        """
        The vector field used to generate the data.

        Args:
            t (float): a timestep (not used).
            y (Tuple): the species concentrations at timestep t of shape (n_species, ).
            args (Tuple): the reaction rates of shape (n_k, ).

        Returns:
            jnp.ndarray: The changes in concentrations for all species involved (shape (n_species, )).
        """
        ...

    @property
    def k_scale(self) -> float:
        """
        Returns:
            float: the std of the reaction rates involved in the reaction.
        """
        return self._k_scale

    @property
    def n_k(self) -> int:
        """
        Returns:
            int: the number of reaction rates involved in the reaction.
        """
        if self._n_k is None:
            raise NotImplementedError("Please specify the number of reaction rate coefficients in the init function of "
                                      "the ReactionWrapper.")
        return self._n_k

    @property
    def loc_k(self) -> List[float]:
        """
        Returns:
            List: the means of each of the reaction rates k_i.
        """
        if self._loc_k is None:
            raise NotImplementedError("Please specify the number of reaction rate coefficients in the init function of "
                                      "the ReactionWrapper.")
        return self._loc_k

    @property
    def n_species(self) -> int:
        """
        Returns:
            int: the number of species involved in the reaction.
        """
        if self._n_species is None:
            raise NotImplementedError("Please specify the number of reaction rate coefficients in the init function of "
                                      "the ReactionWrapper.")
        return self._n_species

    @property
    def ts(self) -> jnp.ndarray:
        """
        Returns:
            jnp.ndarray: the timesteps over which the reaction is defined.
        """
        if self._ts is None:
            raise NotImplementedError("Please specify the number of reaction rate coefficients in the init function of "
                                      "the ReactionWrapper.")
        return self._ts

    @property
    def species_names(self):
        return None

    def y0(self, key: jax.random.PRNGKey, loc: float = 10.0, scale: float = 0.01) -> jnp.ndarray:
        """
        Calculate the initial distribution of species concentrations.

        Args:
            key (jax.random.PRNGKey): a jax PRNGKey.
            loc (float): the mean value of the initial distribution.
            scale (float): the scale of the noise around the initial distribution.

        Returns:
            jnp.ndarray: the initial distribution of species concentrations of shape (n_species, ).
        """
        A0 = loc * jax.random.multivariate_normal(key, jax.numpy.array([1]), jax.numpy.array([[scale]]), ()).squeeze()
        y0 = jnp.zeros(self.n_species).at[0].set(A0)
        return y0

    @property
    def measured_species(self):
        return jnp.arange(self.n_species)

    @property
    def n_measured_species(self):
        return self.measured_species.shape[-1]
