from typing import Union, Callable, Tuple

from .neural_networks import LSTM, AttentiveLSTM
from ..data import ReactionWrapper

import jax.numpy as jnp
import jax.tree_util as jtu

from diffrax import ODETerm, AbstractTerm
from diffrax.term import _sum

from jaxtyping import PyTree, Scalar


class SingleTerm(ODETerm):
    def __init__(self, vector_field: Callable):
        self.vector_field = vector_field

    def flat_vf(self, t: Scalar, y: PyTree, args: PyTree) -> PyTree:
        """
        The output of the network. In contrast to `vf`, this function does not broadcast the network output to a
            pytree of the shape of y.

                Represents a function $f(t, y(t), args)$.

            Args:
                t: the integration time.
                y: the evolving state; a PyTree of structure $T$.
                args: any static arguments as passed to [`diffrax.diffeqsolve`][].

            Returns:
                A jnp.ndarray representing the network output.
        """
        # Calculate the network output as the output of the vector field
        network_out = self.vector_field(t, y, args)

        return network_out


class RecurrentTerm(ODETerm):
    network: Union[LSTM, AttentiveLSTM]
    ts: jnp.ndarray
    ys: jnp.ndarray

    def __init__(self, network: Union[LSTM, AttentiveLSTM], ts: jnp.ndarray, ys: jnp.ndarray):
        """**Arguments:**

        - `network``: The neural network to combine with the term.
        - `ts`: The timepoints of the data point.
        - `ys`: The values associated with the data point.
        """
        super().__init__(network)  # dummy variable (in essence super().vector_field and network do the same thing)
        self.network = network
        self.ts = ts
        self.ys = ys

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> PyTree:
        network_out = self.flat_vf(t, y, args)

        if jtu.tree_structure(network_out) != jtu.tree_structure(y):
            raise ValueError(
                "The vector field inside `RecurrentTerm` must return a pytree with the "
                "same structure as `y0`."
            )

        return jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, jnp.shape(yi)), network_out, y)

    def flat_vf(self, t: Scalar, y: PyTree, args: PyTree) -> PyTree:
        """
        The output of the network. In contrast to `vf`, this function does not broadcast the network output to a
            pytree of the shape of y.

                Represents a function $f(t, y(t), args)$.

            Args:
                t: the integration time.
                y: the evolving state; a PyTree of structure $T$.
                args: any static arguments as passed to [`diffrax.diffeqsolve`][].

            Returns:
                A jnp.ndarray representing the network output.
        """
        # Create a mask to include all training t's before the t the solver is at, while excluding future data
        # mask = jnp.asarray(self.ts <= t)
        # mask = jnp.outer(mask, mask)
        mask = jnp.tril(jnp.ones((self.ts.shape[0], self.ts.shape[0])))

        # Calculate the network output as the output of the vector field
        # network_out = self.network(self.ts, self.ys, args, mask)
        network_out = self.network(t, y, args, mask)

        return network_out


class ExpandTerm(SingleTerm):
    reaction: ReactionWrapper
    species_index: int
    infer_k: bool

    def __init__(self, vector_field: Callable, reaction: ReactionWrapper, infer_k: bool = False,
                 species_index: int = None):
        super().__init__(vector_field)
        self.reaction = reaction
        self.infer_k = infer_k
        self.species_index = species_index

    def flat_vf(self, t: Scalar, y: PyTree, args: PyTree) -> jnp.ndarray:
        """The output of the network. In contrast to `vf`, this function does not broadcast the network output to a
            pytree of the shape of y.

                Represents a function $f(t, y(t), args)$.

            Args:
                t: the integration time.
                y: the evolving state; a PyTree of structure $T$.
                args: any static arguments as passed to [`diffrax.diffeqsolve`][].

            Returns:
                A jnp.ndarray representing the network output.
        """
        network_out = self.vector_field(t, y[self.reaction.measured_species], args)

        n_out = self.reaction.n_species + self.reaction.n_k if self.infer_k else self.reaction.n_species

        if self.species_index is not None:
            index = self.reaction.measured_species[self.species_index]
        else:
            index = self.reaction.measured_species

        if network_out.shape[-1] < n_out:  # Bug hazard in species ordering
            vf_intermediate = jnp.zeros(n_out)
            if self.infer_k:
                network_out = vf_intermediate.at[index].set(network_out[:-self.reaction.n_k])
            else:
                network_out = vf_intermediate.at[index].set(network_out.squeeze())

        return network_out

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> Tuple[PyTree, ...]:
        # Calculate the network output as the output of the vector field
        vf_out = self.flat_vf(t, y, args)

        if jtu.tree_structure(vf_out) != jtu.tree_structure(y):
            raise ValueError(
                "The vector field inside `RecurrentTerm` must return a pytree with the same structure as `y0`."
            )

        return jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, jnp.shape(yi)), vf_out, y)


class AsymmetricExpandTerm(SingleTerm):
    reaction: ReactionWrapper

    def __init__(self, vector_field: Callable, reaction: ReactionWrapper):
        super().__init__(vector_field)
        self.reaction = reaction

    def flat_vf(self, t: Scalar, y: PyTree, args: PyTree) -> jnp.ndarray:
        """The output of the network. In contrast to `vf`, this function does not broadcast the network output to a
            pytree of the shape of y.

                Represents a function $f(t, y(t), args)$.

            Args:
                t: the integration time.
                y: the evolving state; a PyTree of structure $T$.
                args: any static arguments as passed to [`diffrax.diffeqsolve`][].

            Returns:
                A jnp.ndarray representing the network output.
        """
        network_out = self.vector_field(t, y[self.reaction.measured_species], args)

        return network_out

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> Tuple[PyTree, ...]:
        # Calculate the network output as the output of the vector field
        vf_out = self.flat_vf(t, y, args)

        if jtu.tree_structure(vf_out) != jtu.tree_structure(y):
            raise ValueError(
                "The vector field inside `RecurrentTerm` must return a pytree with the "
                "same structure as `y0`."
            )

        return jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, jnp.shape(yi)), vf_out, y)


class ShareTerm(AbstractTerm):
    network: Union[RecurrentTerm, SingleTerm, ExpandTerm]
    reaction: ReactionWrapper
    n_terms: int

    def __init__(self, network: [RecurrentTerm, SingleTerm, ExpandTerm], reaction: ReactionWrapper):
        self.network = network
        self.reaction = reaction
        self.n_terms = 2

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> Tuple[PyTree, ...]:
        # Calculate the network output as the output of the vector field
        network_total = self.network.flat_vf(t, y, args)
        nn_out = network_total[:-self.reaction.n_k]
        reaction_rates = network_total[-self.reaction.n_k:]

        # Calculate the output of the vector field given the reaction rates from the network
        vf_out = self.reaction.modelled_vector_field(t, y, reaction_rates)

        # Broadcast the outputs to the correct shape
        outputs = [nn_out, vf_out]
        for i, out in enumerate(outputs):
            if jtu.tree_structure(out) != jtu.tree_structure(y):
                raise ValueError(
                    "The vector field inside `ODETerm` must return a pytree with the "
                    "same structure as `y0`."
                )
            outputs[i] = jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, jnp.shape(yi)), out, y)
        return tuple(outputs)

    def contr(self, t0: Scalar, t1: Scalar) -> Tuple[PyTree, ...]:
        return tuple([t1 - t0 for _ in range(self.n_terms)])

    def prod(self, vf: Tuple[PyTree, ...], control: Tuple[PyTree, ...]) -> Tuple[PyTree, ...]:
        out = [
            jtu.tree_map(lambda v: control_ * v, vf_)
            for vf_, control_ in zip(vf, control)
        ]
        return jtu.tree_map(_sum, *out)


class AminoTerm(AbstractTerm):
    network: Union[RecurrentTerm, SingleTerm]
    reaction: ReactionWrapper
    n_terms: int

    def __init__(self, network: [RecurrentTerm, SingleTerm], reaction: ReactionWrapper):
        self.network = network
        self.reaction = reaction
        self.n_terms = 2

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> Tuple[PyTree, ...]:
        # Calculate the network output as the output of the vector field
        nn_out = self.network.flat_vf(t, y[self.reaction.measured_species], args)
        nn_embedded = jnp.zeros(self.reaction.n_species).at[self.reaction.measured_species].set(nn_out)

        # Calculate the output of the vector field given the reaction rates from the network
        vf_out = self.reaction.modelled_vector_field(t, y, args)

        # Broadcast the outputs to the correct shape
        outputs = [nn_embedded, vf_out]
        for i, out in enumerate(outputs):
            if jtu.tree_structure(out) != jtu.tree_structure(y):
                raise ValueError(
                    "The vector field inside `ODETerm` must return a pytree with the "
                    "same structure as `y0`."
                )
            outputs[i] = jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, jnp.shape(yi)), out, y)
        return tuple(outputs)

    def contr(self, t0: Scalar, t1: Scalar) -> Tuple[PyTree, ...]:
        return tuple([t1 - t0 for _ in range(self.n_terms)])

    def prod(self, vf: Tuple[PyTree, ...], control: Tuple[PyTree, ...]) -> Tuple[PyTree, ...]:
        out = [
            jtu.tree_map(lambda v: control_ * v, vf_)
            for vf_, control_ in zip(vf, control)
        ]
        return jtu.tree_map(_sum, *out)


class RateTerm(ODETerm):
    network: Union[RecurrentTerm, SingleTerm, ExpandTerm]
    reaction: ReactionWrapper

    def __init__(self, network: [RecurrentTerm, SingleTerm, ExpandTerm], reaction: ReactionWrapper):
        super().__init__(network)  # dummy variable (in essence super().vector_field and network do the same thing)
        self.network = network
        self.reaction = reaction

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> Tuple[PyTree, ...]:
        # Calculate the network output as the output of the vector field
        reaction_rates = self.network.flat_vf(t, y, args)

        # Calculate the output of the vector field given the reaction rates from the network
        vf_out = self.reaction.modelled_vector_field(t, y, reaction_rates)

        # Broadcast the outputs to the correct shape
        if jtu.tree_structure(vf_out) != jtu.tree_structure(y):
            raise ValueError(
                "The vector field inside `ODETerm` must return a pytree with the "
                "same structure as `y0`."
            )
        return jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, jnp.shape(yi)), vf_out, y)


class FlowTerm(SingleTerm):
    reaction: ReactionWrapper

    def __init__(self, vector_field: Callable, reaction: ReactionWrapper, ):
        super().__init__(vector_field)
        self.reaction = reaction

    def flat_vf(self, t: Scalar, y: PyTree, args: PyTree) -> jnp.ndarray:
        """The output of the network. In contrast to `vf`, this function does not broadcast the network output to a
            pytree of the shape of y.

                Represents a function $f(t, y(t), args)$.

            Args:
                t: the integration time.
                y: the evolving state; a PyTree of structure $T$.
                args: any static arguments as passed to [`diffrax.diffeqsolve`][].

            Returns:
                A jnp.ndarray representing the network output.
        """
        network_out = self.vector_field(t, y, args)
        network_out = jnp.append(network_out, jnp.zeros(self.reaction.n_species))

        return network_out

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> Tuple[PyTree, ...]:
        # Calculate the network output as the output of the vector field
        vf_out = self.flat_vf(t, y, args)

        if jtu.tree_structure(vf_out) != jtu.tree_structure(y):
            raise ValueError(
                "The vector field inside `RecurrentTerm` must return a pytree with the same structure as `y0`."
            )

        return jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, 2 * self.reaction.n_species), vf_out, y)


class NNFlowTerm(SingleTerm):
    reaction: ReactionWrapper
    species_index: int

    def __init__(self, vector_field: Callable, reaction: ReactionWrapper, species_index: int = None):
        super().__init__(vector_field)
        self.reaction = reaction
        self.species_index = species_index

    def flat_vf(self, t: Scalar, y: PyTree, args: PyTree) -> jnp.ndarray:
        """The output of the network. In contrast to `vf`, this function does not broadcast the network output to a
            pytree of the shape of y.

                Represents a function $f(t, y(t), args)$.

            Args:
                t: the integration time.
                y: the evolving state; a PyTree of structure $T$.
                args: any static arguments as passed to [`diffrax.diffeqsolve`][].

            Returns:
                A jnp.ndarray representing the network output.
        """
        network_out = self.vector_field(t, jnp.append(y[self.reaction.measured_species], args['flow_in']), args)

        if self.species_index is not None:
            index = self.reaction.measured_species[self.species_index]
        else:
            index = self.reaction.measured_species

        vf_intermediate = jnp.zeros(2 * self.reaction.n_species)
        network_out = vf_intermediate.at[index].set(network_out)
        return network_out

    def vf(self, t: Scalar, y: PyTree, args: PyTree) -> Tuple[PyTree, ...]:
        # Calculate the network output as the output of the vector field
        vf_out = self.flat_vf(t, y, args)

        if jtu.tree_structure(vf_out) != jtu.tree_structure(y):
            raise ValueError(
                "The vector field inside `RecurrentTerm` must return a pytree with the same structure as `y0`."
            )

        return jtu.tree_map(lambda o, yi: jnp.broadcast_to(o, 2 * self.reaction.n_species), vf_out, y)
