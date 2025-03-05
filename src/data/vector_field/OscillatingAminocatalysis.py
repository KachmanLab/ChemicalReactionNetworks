from typing import Tuple

import jax
import numpy as np
import jax.numpy as jnp
from ..ReactionWrapper import ReactionWrapper


class OscillatingAminocatalysis(ReactionWrapper):
    """
    Model the reaction as described in [1].

    [1] ter Harmsel, M., Maguire, O.R., Runikhina, S.A. et al.
    A catalytically active oscillator made from small organic molecules.
    Nature 621, 87–93 (2023). https://doi.org/10.1038/s41586-023-06310-2
    """

    def __init__(self, k_scale: float = 0.1, n_steps: int = 100, space_velocity: float = 1e-4, multiplier: float = 1,
                 ts: np.ndarray = None, y_in: jnp.ndarray = None):
        """

        Args:
            k_scale: The standard deviation that is used to draw reaction rates with.
            space_velocity: The relation between volumetric flow rate and reactor volume in a chemical reactor.
            n_steps: The number of timesteps to simulate.
            multiplier: the scale with which the reaction rates should be multiplied.
        """
        super().__init__(k_scale)
        self._n_k = 4
        self._loc_k = np.array([2.02e-2, 6.02e-1, 2.22e2, 2.75e-3]) * multiplier  # unit: (M^{-1}, s^{-1})
        self._n_species = 7
        self.sv = space_velocity * multiplier
        self._ts = jnp.linspace(0, 172800 / multiplier, n_steps) if ts is None else ts
        self.multiplier = multiplier
        self.y_in = y_in if y_in is not None else jnp.array([0, 100e-3, 30e-3, 1.8, 0, 0, 0])

    def generative_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        """
        Calculate the concentrations of the chemical species according to p.26 of the supplementary material [1].
        https://www.nature.com/articles/s41586-023-06310-2#Sec3

        1 Piperidine
        2 Fmoc-piperidine
        3 P-nitrophenyl acetate (Inh1, fast)
        4 Phenyl acetate (Inh2, slow)
        5 N-methylpiperidine
        6 DBF
        7 pipAc

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations ('piperidine', 'Fmoc-piperidine', 'p-nitrophenyl acetate',
                'phenyl acetate', 'N-methylpiperidine','dibenzofulvene', 'N-acetyl piperidine') at time t.
            args (dict): The extra arguments provided to the function,
                should contain:
                    reaction_rates (Tuple): a tuple of the reaction rates (k_tr, k_ac, k_inh1, k_inh2).
                may contain:
                    y_in (Tuple): a tuple of the influx (FP_in, Inh1_in, Inh2_in).
                order: (k_tr, k_ac, k_inh1, k_inh2, FP_in, Inh1_in, Inh2_in, random_key)

        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the seven species.
        """
        # Get reaction rates
        kini, kac, kInh1, kInh2 = args["reaction_rates"][:self.n_k]

        # Get the flow influx
        FP_in, Inh1_in, Inh2_in = self.get_influx(args)

        # Translate the indices to the species
        P, FP, Inh1, Inh2, NMePip, DBF, PipAc = y[:self.n_species]

        # Rename the space velocity to match the original R code
        flow = self.sv

        # Calculate changes in concentration
        dFP = -kini * NMePip * FP - kac * P * FP + flow * (FP_in - FP)
        dP = kini * NMePip * FP + kac * P * FP - kInh1 * P * Inh1 - kInh2 * P * Inh2 - flow * P
        dNMePip = 0
        dInh1 = -kInh1 * P * Inh1 + flow * (Inh1_in - Inh1)
        dInh2 = -kInh2 * P * Inh2 + flow * (Inh2_in - Inh2)
        dDBF = kini * NMePip * FP + kac * P * FP - flow * DBF
        dPipAc = kInh1 * P * Inh1 + kInh2 * P * Inh2 - flow * PipAc

        # Return changes
        return jnp.array([dP, dFP, dInh1, dInh2, dNMePip, dDBF, dPipAc])

    def get_influx(self, args: dict) -> Tuple[float, float, float]:
        if args["flow_in"] is None:
            y_in = self.y_in
        else:
            y_in = args["flow_in"]

        FP_in = y_in[1]
        Inh1_in = y_in[2]
        Inh2_in = y_in[3]
        return FP_in, Inh1_in, Inh2_in

    def modelled_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        return self.generative_vector_field(t, y, args)

    def y0(self, key: jax.random.PRNGKey = None, minval: float = 9.0, maxval: float = 11.0) -> jnp.ndarray:
        return jnp.array([0, 100e-3, 30e-3, 1.8, 5e-3, 0, 0])

    @property
    def species_names(self):
        return ['Piperidine', 'Fmoc-piperidine', 'P-nitrophenyl acetate', 'Phenyl acetate', 'N-methylpiperidine',
                'Dibenzofulvene', 'N-acetyl piperidine']

    @property
    def measured_species(self):
        return jnp.array([1, 5, 6])

    def __str__(self):
        return "OscillatingAminocatalysis"


class OpenOscillatingAminocatalysis(OscillatingAminocatalysis):
    def modelled_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        """
        Calculate the concentrations of the chemical species according to p.26 of the supplementary material [1].
        https://www.nature.com/articles/s41586-023-06310-2#Sec3

         In this reaction, there's an open system modelled by subtracting 0.02M DBF at each timestep

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations ('piperidine', 'Fmoc-piperidine', 'p-nitrophenyl acetate',
                'phenyl acetate', 'N-methylpiperidine','dibenzofulvene', 'N-acetyl piperidine') at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates (k_tr, k_ac, k_inh1, k_inh2).

        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the seven species.
        """
        # Get reaction rates
        kini, kac, kInh1, kInh2 = args[:self.n_k]

        # Translate the indices to the species
        P, FP, Inh1, Inh2, NMePip, DBF, PipAc = y

        # Rename the space velocity to match the original R code
        flow = self.sv

        # Get the flow influx
        FP_in, Inh1_in, Inh2_in = self.get_influx(args)

        # Calculate changes in concentration
        dFP = -kini * NMePip * FP - kac * P * FP + flow * (FP_in - FP)
        dP = kini * NMePip * FP + kac * P * FP - kInh1 * P * Inh1 - kInh2 * P * Inh2 - flow * P
        dNMePip = 0
        dInh1 = -kInh1 * P * Inh1 + flow * (Inh1_in - Inh1)
        dInh2 = -kInh2 * P * Inh2 + flow * (Inh2_in - Inh2)
        dDBF = kini * NMePip * FP + kac * P * FP - flow * DBF - 0.02  # the vf does not know about an 0.02 influx of DBF
        dPipAc = kInh1 * P * Inh1 + kInh2 * P * Inh2 - flow * PipAc

        # Return changes
        return jnp.array([dP, dFP, dInh1, dInh2, dNMePip, dDBF, dPipAc])

    def __str__(self):
        return "OpenOscillatingAminocatalysis"


class MissingOscillatingAminocatalysis(OscillatingAminocatalysis):
    def modelled_vector_field(self, t: float, y: Tuple, args: dict) -> jnp.ndarray:
        """
        Calculate the concentrations of the chemical species according to p.26 of the supplementary material [1].
        https://www.nature.com/articles/s41586-023-06310-2#Sec3

        Yet, part of the slow inhibition reaction is missing from this vector field.

        Args:
            t (float): a timestep (not used).
            y (Tuple): a tuple of the concentrations ('piperidine', 'Fmoc-piperidine', 'p-nitrophenyl acetate',
                'phenyl acetate', 'N-methylpiperidine','dibenzofulvene', 'N-acetyl piperidine') at time t.
            args (dict): The extra arguments provided to the function, should contain:
                reaction_rates (Tuple): a tuple of the reaction rates (k_tr, k_ac, k_inh1, k_inh2).

        Returns:
            jnp.ndarray: the jnp array of the updated concentrations of the seven species.
        """
        # Get reaction rates
        kini, kac, kInh1, kInh2 = args[:self.n_k]

        # Translate the indices to the species
        P, FP, Inh1, Inh2, NMePip, DBF, PipAc = y

        # Rename the space velocity to match the original R code
        flow = self.sv

        # Get the flow influx
        FP_in, Inh1_in, Inh2_in = self.get_influx(args)

        # Calculate changes in concentration
        dFP = -kini * NMePip * FP - kac * P * FP + flow * (FP_in - FP)
        dP = kini * NMePip * FP + kac * P * FP - kInh1 * P * Inh1 - kInh2 * P * Inh2 - flow * P
        dNMePip = 0
        dInh1 = -kInh1 * P * Inh1 + flow * (Inh1_in - Inh1)
        dInh2 = -kInh2 * P * Inh2 + flow * (Inh2_in - Inh2)
        dDBF = kini * NMePip * FP + kac * P * FP - flow * DBF
        # dPipAc = kInh1 * P * Inh1 + kInh2 * P * Inh2 - flow * PipAc
        dPipAc = kInh1 * P * Inh1 - flow * PipAc  # "Wrong" vector field

        # Return changes
        return jnp.array([dP, dFP, dInh1, dInh2, dNMePip, dDBF, dPipAc])

    def y0(self, key: jax.random.PRNGKey = None, minval: float = 9.0, maxval: float = 11.0) -> jnp.ndarray:
        return jnp.array([0, 100e-3, 30e-3, 1.8, 5e-3, 0, 0])

    def __str__(self):
        return "MissingOscillatingAminocatalysis"
