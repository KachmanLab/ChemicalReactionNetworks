# Adapted from https://docs.kidger.site/diffrax/examples/neural_ode/
from abc import abstractmethod
from typing import (
    Callable,
    Tuple,
)

import jaxtyping
import numpy as np

from ..data import ReactionWrapper
from .neural_networks import CustomMLP, LSTM, AttentiveLSTM, AttentiveRNN, BaseNetwork, StackedLSTM
from .custom_terms import RecurrentTerm, ShareTerm, SingleTerm, ExpandTerm, RateTerm, FlowTerm, NNFlowTerm

import diffrax
import equinox as eqx

from diffrax import AbstractTerm, MultiTerm, AbstractSolver

import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jrandom
from jax import Array


class BaseODE(eqx.Module):
    species_index: int

    def __init__(self, species_index: int = None, **kwargs):
        self.species_index = species_index

    @staticmethod
    def solve(ode_term, ts, ys, solver, args, rtol, atol):

        solution = diffrax.diffeqsolve(
            ode_term,
            solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=ts[1] - ts[0],
            y0=ys[0, :],
            stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
            # stepsize_controller=diffrax.PIDController(rtol=1e-10, atol=1e-10),
            saveat=diffrax.SaveAt(ts=ts),
            args=args,
            # Sometimes the dataset is too oscillatory to handle with the default number of steps, requiring max_steps
            # to be increased. See the full discussion here: https://github.com/patrick-kidger/diffrax/issues/268
            max_steps=16 ** 5,  # should be a power with base 16
            throw=True
        )
        return solution

    @staticmethod
    def init_network(activation, data_size, depth, dropout_rate, key, network, out_size, width_size, hidden_dimension,
                     context_width) -> BaseNetwork:
        if network.upper() == 'LSTM':
            return LSTM(data_size, out_size, depth, key=key)
        if network.upper() == 'STACKEDLSTM':
            return StackedLSTM(data_size, out_size, hidden_dimension, depth, width_size, activation=activation, key=key)
        elif network.upper() == 'ATTENTIVERNN':
            return AttentiveRNN(data_size, out_size, depth, context_width=context_width, key=key)
        elif network.upper() == 'ATTENTIVELSTM':
            return AttentiveLSTM(data_size, out_size, depth, context_width=context_width, key=key)
        else:
            return CustomMLP(data_size, out_size, width_size, depth, dropout_rate=dropout_rate, activation=activation,
                             key=key)

    @staticmethod
    @abstractmethod
    def nn_wrap(a: jnp.ndarray) -> jnp.ndarray:
        pass


class ODE(BaseODE):
    reaction: ReactionWrapper
    solver: diffrax.AbstractSolver
    atol: float
    rtol: float

    def __init__(self, reaction: ReactionWrapper = None, solver: diffrax.AbstractSolver = diffrax.Tsit5(), *,
                 atol: float = 1e-9, rtol: float = 1e-9, **kwargs):
        super().__init__(**kwargs)
        self.reaction = reaction
        self.solver = solver
        self.atol = atol
        self.rtol = rtol

    def __call__(self, ts, ys, flow_in: np.ndarray, key: jrandom.PRNGKey, inference: bool = False):
        kwargs = {"reaction_rates": self.reaction.loc_k, "PRNGKey": key, "flow_in": flow_in}
        solution = self.solve(diffrax.ODETerm(self.reaction.modelled_vector_field), ts, ys, self.solver, kwargs,
                              self.rtol, self.atol)
        return solution.ys

    @staticmethod
    def nn_wrap(a: jnp.ndarray) -> jnp.ndarray:
        """
        Wraps a single data point into the required dimensions.

        Args:
            a (jnp.ndarray): A data point containing multiple time steps.

        Returns:
            jnp.ndarray:
        """
        return a[-1, ...]


class NeuralODE(BaseODE):
    nn: BaseNetwork
    recurrent: bool
    solver: diffrax.AbstractSolver
    atol: float
    rtol: float

    def __init__(self, data_size, width_size, depth, network: str, context_width: int = 3, hidden_dimension: int = 8,
                 activation: Callable = jnn.relu, solver: diffrax.AbstractSolver = diffrax.Tsit5(),
                 recurrent: bool = False, dropout_rate: float = 0.0, *, key, atol: float = 1e-8, rtol: float = 1e-8,
                 **kwargs):
        super().__init__(**kwargs)
        self.nn = self.init_network(activation, data_size, depth, dropout_rate, key, network, data_size, width_size,
                                    hidden_dimension, context_width=context_width)
        self.recurrent = recurrent
        self.solver = solver
        self.atol = atol
        self.rtol = rtol

    def __call__(self, ts, ys, key=None, inference=False):
        nn = eqx.nn.inference_mode(self.nn, value=inference)

        ode_term = RecurrentTerm(network=nn, ys=ys, ts=ts) if self.recurrent else diffrax.ODETerm(nn)

        solution = self.solve(ode_term, ts, ys, self.solver, {"PRNGKey": key}, self.rtol, self.atol)

        return solution.ys

    @staticmethod
    def nn_wrap(a: jnp.ndarray) -> jnp.ndarray:
        """
        Wraps a single data point into the required dimensions.

        Args:
            a (jnp.ndarray): A data point containing multiple time steps.

        Returns:
            jnp.ndarray:
        """
        return a[-1, ...]


class UDE(BaseODE):
    nn: BaseNetwork
    infer_k: bool
    flow_in: bool
    recurrent: bool
    reaction: ReactionWrapper
    solver: diffrax.AbstractSolver
    hidden_dimension: int
    atol: float
    rtol: float

    def __init__(self, width, depth, reaction: ReactionWrapper = None, network: str = 'MLP',
                 recurrent: bool = False, context_width: int = 3, infer_k: bool = False, flow_in: bool = False,
                 solver: diffrax.AbstractSolver = diffrax.Tsit5(), dropout_rate: float = 0.0,
                 activation: Callable = jnn.relu, hidden_dimension: int = 8, *, key, atol: float = 1e-8,
                 rtol: float = 1e-8, nn: BaseNetwork = None, **kwargs):
        super().__init__(**kwargs)

        if infer_k:
            out_size = reaction.n_measured_species + reaction.n_k
        else:
            out_size = reaction.n_measured_species

        if flow_in:
            in_size = reaction.n_measured_species + reaction.n_species
        else:
            in_size = reaction.n_measured_species

        if nn is None:
            self.nn = self.init_network(activation, in_size, depth, dropout_rate, key, network,
                                        out_size, width, hidden_dimension, context_width)
        else:
            self.nn = nn

        self.hidden_dimension = hidden_dimension
        self.infer_k = infer_k
        self.flow_in = flow_in
        self.recurrent = recurrent
        self.reaction = reaction
        self.solver = solver
        self.atol = atol
        self.rtol = rtol

    def __call__(self, ts, ys, key: jrandom.PRNGKey, inference: bool = False, flow_in: Array = None):
        nn = eqx.nn.inference_mode(self.nn, value=inference)

        if self.recurrent:
            nn_term = RecurrentTerm(network=nn, ys=ys, ts=ts)
        else:
            nn_term = ExpandTerm(nn, reaction=self.reaction, infer_k=self.infer_k)

        if self.infer_k:
            ode_term = ShareTerm(nn_term, self.reaction)

        elif self.flow_in:
            theoretical_term = FlowTerm(self.reaction.modelled_vector_field, self.reaction)
            nn_term = NNFlowTerm(nn, self.reaction)
            ode_term = diffrax.MultiTerm(theoretical_term, nn_term)

            # Concatenate data -> shape = [time points, concentrations + phase_diagram_location]
            blow_flow = jnp.repeat(flow_in[jnp.newaxis, :], ys.shape[0], axis=0)
            ys = jnp.append(ys, blow_flow, axis=-1)

        else:
            theoretical_term = diffrax.ODETerm(self.reaction.modelled_vector_field)
            ode_term = diffrax.MultiTerm(theoretical_term, nn_term)

        kwargs = {"reaction_rates": self.reaction.loc_k, "flow_in": flow_in, "PRNGKey": key}
        solution = self.solve(ode_term, ts, ys, self.solver, kwargs, self.rtol, self.atol)

        return solution.ys

    @staticmethod
    def interactive_solve(term: MultiTerm, ts: Array, ys: Array, solver: AbstractSolver,
                          args: jaxtyping.PyTree, rtol: float, atol: float):
        """
        Solve the differential equation while propagating the hidden state of the LSTM over the solver steps.
        Currently only applicable to RNNs.

        Based on https://docs.kidger.site/diffrax/usage/manual-stepping/

        Args:
            term (AbstractTerm): An ODE term.
            ts (Array): A one-dimensional array of time points.
            ys (Array): A two-dimensional array of outcomes (timepoints, features)
            solver (AbstractSolver): An ODE solver.
            args (PyTree): A dictionary of arguments that is provided during the solve.
            rtol (float): The rtol of the solver.
            atol (float): The atol of the solver.

        Returns:
            The solver solution.
        """
        t_prev = ts[0]
        t1 = ts[-1]
        y = ys[0]
        dt0 = ts[1] - ts[0]
        t_next = ts[0] + dt0
        state = solver.init(term, t_prev, t_next, ys[0], args)

        network = term.terms[-1]
        args['initial_state'] = network.get_initial_state()

        solution_ys = jnp.zeros_like(ys)
        i = 0

        while t_prev < t1:
            # Make a step
            hidden_state = network.get_carry(t_prev, y, args)
            y, error_estimate, info, state, success = solver.step(term, t_prev, t_next, y, args, state, made_jump=False)

            # Update state
            t_prev = t_next
            t_next = min(t_prev + dt0, t1)
            args['initial_state'] = hidden_state

            # Save the outcome
            solution_ys[i, :] = y
            i += 1

        return solution_ys

    def nn_wrap(self, a: jnp.ndarray) -> jnp.ndarray:
        """
        Wraps a single data point into the required dimensions.

        Args:
            a (jnp.ndarray): A data point containing multiple time steps.

        Returns:
            jnp.ndarray:
        """
        if self.recurrent:
            return a
        return a[-1, ...]


class RateODE(BaseODE):
    nn: BaseNetwork
    reaction: ReactionWrapper
    recurrent: bool
    solver: diffrax.AbstractSolver
    atol: float
    rtol: float
    args: Tuple

    def __init__(self, width, depth, reaction: ReactionWrapper = None, network: str = 'MLP',
                 recurrent: bool = False, context_width: int = 3,
                 solver: diffrax.AbstractSolver = diffrax.Tsit5(), dropout_rate: float = 0.0,
                 activation: Callable = jnn.relu, hidden_dimension: int = 8, *, key, args, atol: float = 1e-8,
                 rtol: float = 1e-8,
                 nn: BaseNetwork = None, **kwargs):
        super().__init__(**kwargs)

        if nn is None:
            self.nn = self.init_network(activation, reaction.n_species, depth, dropout_rate, key, network,
                                        reaction.n_k, width, hidden_dimension, context_width)
        else:
            self.nn = nn
        self.recurrent = recurrent
        self.solver = solver
        self.atol = atol
        self.rtol = rtol
        self.reaction = reaction
        self.args = args

    def __call__(self, ts, ys, key=None, inference=False):

        if ys.shape[-1] < self.reaction.n_species:
            modelled = jnp.zeros((ys.shape[0], self.reaction.n_species))
            ys = modelled.at[:, self.reaction.measured_species].set(ys)

        nn = eqx.nn.inference_mode(self.nn, value=inference)

        if self.recurrent:
            nn_term = RecurrentTerm(network=nn, ys=ys, ts=ts)
        else:
            # nn_term = AsymmetricExpandTerm(nn, reaction=self.reaction)
            nn_term = SingleTerm(nn)
            # nn_term = ExpandTerm(nn, reaction=self.reaction, infer_k=False)

        ode_term = RateTerm(nn_term, self.reaction)

        kwargs = {"reaction_rates": self.reaction.loc_k, "PRNGKey": key}
        solution = self.solve(ode_term, ts, ys, self.solver, kwargs, self.rtol, self.atol)

        return solution.ys

    @staticmethod
    def nn_wrap(a: jnp.ndarray) -> jnp.ndarray:
        """
        Wraps a single data point into the required dimensions.

        Args:
            a (jnp.ndarray): A data point containing multiple time steps.

        Returns:
            jnp.ndarray:
        """
        return a[-1, ...]


class SingularNODE(BaseODE):
    nn: BaseNetwork
    reaction: ReactionWrapper
    species_index: int
    solver: diffrax.AbstractSolver
    hidden_dimension: int
    atol: float
    rtol: float

    def __init__(self, width, depth, reaction: ReactionWrapper, species_index: int, network: str,
                 solver: diffrax.AbstractSolver, activation: Callable, hidden_dimension: int, *, key,
                 atol: float = 1e-8, rtol: float = 1e-8, nn: BaseNetwork = None, **kwargs):
        super().__init__(species_index=species_index, **kwargs)
        out_size = 1
        if nn is None:
            self.nn = self.init_network(activation, reaction.n_measured_species, depth, 0.0, key, network,
                                        out_size, width, hidden_dimension, 0)
        else:
            self.nn = nn

        self.hidden_dimension = hidden_dimension
        self.reaction = reaction
        self.species_index = species_index
        self.solver = solver
        self.atol = atol
        self.rtol = rtol

    def __call__(self, ts, ys, key: jrandom.PRNGKey, inference: bool = False, flow_in: Array = None):
        nn = eqx.nn.inference_mode(self.nn, value=inference)
        nn_term = ExpandTerm(nn, reaction=self.reaction, infer_k=False, species_index=self.species_index)

        theoretical_term = diffrax.ODETerm(self.reaction.modelled_vector_field)
        ode_term = diffrax.MultiTerm(theoretical_term, nn_term)

        kwargs = {"reaction_rates": self.reaction.loc_k, "flow_in": flow_in, "PRNGKey": key}
        solution = self.solve(ode_term, ts, ys, self.solver, kwargs, self.rtol, self.atol)

        return solution.ys

    def nn_wrap(self, a: jnp.ndarray) -> jnp.ndarray:
        """
        Wraps a single data point into the required dimensions.

        Args:
            a (jnp.ndarray): A data point containing multiple time steps.

        Returns:
            jnp.ndarray:
        """
        return a[-1, ...]
