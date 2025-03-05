from abc import abstractmethod
from dataclasses import dataclass
from typing import (
    Callable,
    Literal,
    Union,
    List,
    Tuple,
)

import jax.random
from jaxtyping import PRNGKeyArray

import equinox as eqx
from jax import Array
import jax.nn as jnn
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jrandom

from .attention import MultiheadAttentionWeightView


def sliding_window_mask(d: int, window_size: int = 3) -> jnp.ndarray:
    """
    Create a sliding window mask of `window_size` on diagonal `d`.
    Args:
        d (int): The diagonal to center the mask on.
        window_size (int): The size of the window.

    Returns:
        mask (jnp.ndarray): The sliding window mask.
    """
    mask = jnp.zeros((d, d)) + jnp.eye(d, d, 0)
    for i in range(1, (window_size - 1) // 2 + 1):
        mask += jnp.eye(d, d, i)
        mask += jnp.eye(d, d, -i)
    return mask


class BaseNetwork(eqx.Module):
    @abstractmethod
    def __call__(self, t, x, args):
        pass


class MLP(BaseNetwork):
    mlp: eqx.nn.MLP

    def __init__(self, data_size, width_size, depth, *, activation, key, **kwargs):
        super().__init__(**kwargs)
        self.mlp = eqx.nn.MLP(
            in_size=data_size, out_size=data_size, width_size=width_size, depth=depth, activation=activation, key=key,
        )

    def __call__(self, t, y, args):
        return self.mlp(y)


class CustomMLP(BaseNetwork):
    """Dataclass for a more elaborate MLP than eqx.nn.MLP."""

    layers: tuple[eqx.nn.Linear, ...]
    activation: Callable
    final_activation: Callable
    use_bias: bool = eqx.field(static=True)
    use_final_bias: bool = eqx.field(static=True)
    in_size: Union[int, Literal["scalar"]] = eqx.field(static=True)
    out_size: Union[int, Literal["scalar"]] = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)

    def __init__(
            self,
            in_size: Union[int, Literal["scalar"]],
            out_size: Union[int, Literal["scalar"]],
            width_size: int,
            depth: int,
            activation: Callable = jnn.relu,
            # final_activation: Callable = lambda x: x,  # Change back
            final_activation: Callable = jnn.relu,
            use_bias: bool = True,
            use_final_bias: bool = True,
            dropout_rate: float = 0.0,
            *,
            key: PRNGKeyArray,
            **kwargs,
    ):
        """**Arguments**:

        - `in_size`: The input size. The input to the module should be a vector of
            shape `(in_features,)`
        - `out_size`: The output size. The output from the module will be a vector
            of shape `(out_features,)`.
        - `width_size`: The size of each hidden layer.
        - `depth`: The number of hidden layers, including the output layer.
            For example, `depth=2` results in a network with layers:
            [`Linear(in_size, width_size)`, `Linear(width_size, width_size)`,
            `Linear(width_size, out_size)`].
        - `activation`: The activation function after each hidden layer. Defaults to
            ReLU.
        - `final_activation`: The activation function after the output layer. Defaults
            to the identity.
        - `use_bias`: Whether to add on a bias to internal layers. Defaults
            to `True`.
        - `use_final_bias`: Whether to add on a bias to the final layer. Defaults
            to `True`.
        - `key`: A `jax.random.PRNGKey` used to provide randomness for parameter
            initialisation. (Keyword only argument.)

        Note that `in_size` also supports the string `"scalar"` as a special value.
        In this case the input to the module should be of shape `()`.

        Likewise, `out_size` can also be a string `"scalar"`, in which case the
        output from the module will have shape `()`.
        """

        super(eqx.Module).__init__(**kwargs)
        keys = jrandom.split(key, depth + 1)
        layers = []
        if depth == 0:
            layers.append(eqx.nn.Linear(in_size, out_size, use_final_bias, key=keys[0]))
        else:
            layers.append(eqx.nn.Linear(in_size, width_size, use_bias, key=keys[0]))
            for i in range(depth - 1):
                layers.append(eqx.nn.Linear(width_size, width_size, use_bias, key=keys[i + 1]))
            layers.append(eqx.nn.Linear(width_size, out_size, use_final_bias, key=keys[-1]))
        self.layers = tuple(layers)
        self.dropout_rate = dropout_rate
        self.in_size = in_size
        self.out_size = out_size
        self.width_size = width_size
        self.depth = depth
        self.activation = activation
        self.final_activation = final_activation
        self.use_bias = use_bias
        self.use_final_bias = use_final_bias

    @property
    def dropout(self):
        return eqx.nn.Dropout(self.dropout_rate)

    @property
    def normalization(self):
        return eqx.nn.LayerNorm

    def __call__(self, t, x: Array, args) -> Array:
        """**Arguments:**

        - `x`: A JAX array with shape `(in_size,)`. (Or shape `()` if
            `in_size="scalar"`.)
        - `args`: A tuple containing the key needed for dropout. The key is the last element of the tuple.

        **Returns:**

        A JAX array with shape `(out_size,)`. (Or shape `()` if `out_size="scalar"`.)
        """
        if x.shape[0] > 1:
            x = x.squeeze()
        key = args["PRNGKey"]
        x = self.normalization(shape=self.in_size)(x)
        for layer in self.layers[:-1]:
            key, dropout_key = jrandom.split(key, 2)
            x = layer(x)
            x = self.normalization(shape=layer.out_features)(x)
            x = self.activation(x)
            x = self.dropout(x, key=dropout_key)
        x = self.layers[-1](x)
        x = self.final_activation(x)
        return x


class LSTM(BaseNetwork):  # try flax
    hidden_size: int
    cell: eqx.Module
    linear: eqx.nn.Linear
    bias: Array
    final_activation: Callable

    def __init__(self, in_size, out_size, hidden_size, final_activation: Callable = lambda x: x, *, key, ):
        ckey, lkey = jrandom.split(key)
        self.hidden_size = hidden_size
        self.cell = eqx.nn.LSTMCell(in_size, hidden_size, key=ckey)
        self.linear = eqx.nn.Linear(hidden_size, out_size, use_bias=True, key=lkey)
        self.bias = jnp.zeros(out_size)
        self.final_activation = final_activation

    def __call__(self, t, x: Array, args, mask=None):
        initial_state = (jnp.zeros(self.hidden_size),
                         jnp.zeros(self.hidden_size),)

        if x.shape[0] > 1:
            x = x.squeeze()
        x = x[jnp.newaxis, :]  # Wrap the training data in a new axis to create a vector

        def scan_fn(state, _x):
            return self.cell(_x, state), None

        (h, c), _ = lax.scan(scan_fn, initial_state, x)
        return self.final_activation(self.linear(h))

    def get_initial_state(self, args) -> Tuple:
        if "initial_state" in args.keys():
            return args['initial_state']
        else:
            return jnp.zeros(self.hidden_size), jnp.zeros(self.hidden_size),


class AttentiveLSTM(BaseNetwork):
    attention: MultiheadAttentionWeightView
    context_width: int
    hidden_size: int
    out_size: int
    number_of_heads: int
    cell: eqx.Module
    linear: eqx.nn.Linear
    bias: jax.Array
    final_activation: Callable

    def __init__(self, in_size, out_size, hidden_size, num_heads=1, context_width: int = 3,
                 final_activation=lambda x: x, *, key):
        ckey, lkey, akey = jrandom.split(key, 3)
        self.hidden_size = hidden_size
        self.cell = eqx.nn.LSTMCell(in_size, hidden_size, key=ckey)
        self.linear = eqx.nn.Linear(hidden_size, out_size, use_bias=False, key=lkey)
        self.bias = jnp.zeros(out_size)
        self.number_of_heads = num_heads
        self.out_size = out_size

        self.attention = MultiheadAttentionWeightView(
            num_heads=num_heads,
            query_size=in_size,
            use_query_bias=True,
            use_key_bias=True,
            use_value_bias=True,
            use_output_bias=True,
            key=akey,
        )

        self.final_activation = final_activation
        self.context_width = context_width

    def __call__(self, t, x, args, mask=None):
        initial_state = (jnp.zeros(self.hidden_size),
                         jnp.zeros(self.hidden_size),)

        if len(x.shape) < 2:
            x = x[jnp.newaxis, :]  # Wrap the training data in a new axis to create a vector

        # mask = sliding_window_mask(x.shape[0], self.context_width)

        def scan_fn(state, _x):
            return self.cell(_x, state), None

        mask = None
        attention_output = self.attention(query=x, key_=x, value=x, key=args[-1], mask=mask)

        (h, c), _ = lax.scan(scan_fn, initial_state, attention_output)

        return self.final_activation(self.linear(h) + self.bias)

    def get_initial_state(self, args) -> Tuple:
        if "initial_state" in args.keys():
            return args['initial_state']
        else:
            return jnp.zeros(self.hidden_size), jnp.zeros(self.hidden_size),


class StackedLSTM(BaseNetwork):
    in_size: int
    hidden_size: int
    cell: eqx.nn.LSTMCell
    linear_layers: List[eqx.nn.Linear]
    bias: Array
    linear_activation: Callable
    final_activation: Callable

    def __init__(self,
                 in_size,
                 out_size,
                 hidden_size,
                 depth: int = 1,
                 width_size: int = 16,
                 activation: Callable = lambda x: x,
                 linear_activation: Callable = jax.nn.leaky_relu,
                 *,
                 use_bias: bool = True,
                 use_final_bias: bool = True,
                 key,
                 ):
        ckey, lkey = jrandom.split(key)
        lkeys = jrandom.split(lkey, max(1, depth))

        self.in_size = in_size
        self.hidden_size = hidden_size
        self.cell = eqx.nn.LSTMCell(in_size, hidden_size, key=ckey)
        self.linear_layers = self.get_linear_layers(depth, hidden_size, width_size, out_size, use_bias, use_final_bias,
                                                    lkeys)
        self.linear_activation = linear_activation
        self.bias = jnp.zeros(out_size)
        self.final_activation = activation

    def get_linear_layers(self, n_layers: int, in_size: int, width_size: int, out_size: int, use_bias: bool,
                          use_final_bias: bool, keys: jrandom.PRNGKey):
        linear_layers = []
        if n_layers == 0:
            linear_layers.append(eqx.nn.Linear(in_size, out_size, use_final_bias, key=keys[0]))
        else:
            linear_layers.append(eqx.nn.Linear(in_size, width_size, use_bias, key=keys[0]))
            for i in range(n_layers - 1):
                linear_layers.append(eqx.nn.Linear(width_size, width_size, use_bias, key=keys[i + 1]))
            linear_layers.append(eqx.nn.Linear(width_size, out_size, use_final_bias, key=keys[-1]))
        return linear_layers

    def __call__(self, t, x: Array, args, mask=None):
        def scan_fn(state, _x):
            return self.cell(_x, state), None

        if x.shape[0] > 1:
            x = x.squeeze()
        x = self.normalization(shape=self.in_size)(x)
        x = x[jnp.newaxis, :]  # Wrap the training data in a new axis to create a vector

        initial_state = self.get_initial_state(args)

        (h, c), _ = lax.scan(scan_fn, initial_state, x)

        for layer in self.linear_layers[:-1]:
            h = layer(h)
            h = self.normalization(shape=layer.out_features)(h)
            h = self.linear_activation(h)
        h = self.linear_layers[-1](h)
        out = self.final_activation(h)

        return out

    def get_initial_state(self, args: dict) -> Tuple:
        if "initial_state" in args.keys():
            return args['initial_state']
        else:
            initializer = jax.nn.initializers.glorot_normal()
            initial_state = initializer(jrandom.PRNGKey(12), (2, self.hidden_size,))
            return initial_state[0], initial_state[1]

    def get_carry(self, t, x: Array, args, mask=None):
        initial_state = self.get_initial_state(args)

        (h, c), _ = lax.scan(self.scan_fn, initial_state, x)
        return c

    @property
    def normalization(self):
        return eqx.nn.LayerNorm


class AttentiveRNN(BaseNetwork):
    attention: MultiheadAttentionWeightView
    context_width: int
    hidden_size: int
    number_of_heads: int
    cell: eqx.Module
    linear: eqx.nn.Linear
    bias: jax.Array
    final_activation: Callable

    def __init__(self, in_size, out_size, hidden_size, num_heads=1, context_width: int = 3,
                 final_activation=lambda x: x, *, key):
        ckey, lkey, akey = jrandom.split(key, 3)
        self.hidden_size = hidden_size
        self.cell = eqx.nn.GRUCell(in_size, hidden_size, key=ckey)
        self.linear = eqx.nn.Linear(hidden_size, out_size, use_bias=False, key=lkey)
        self.bias = jnp.zeros(out_size)
        self.number_of_heads = num_heads
        self.attention = MultiheadAttentionWeightView(
            num_heads=num_heads,
            query_size=in_size,
            use_query_bias=True,
            use_key_bias=True,
            use_value_bias=True,
            use_output_bias=True,
            key=akey,
        )
        self.final_activation = final_activation
        self.context_width = context_width

    def __call__(self, t, x, args: dict, mask=None):
        initial_state = self.get_initial_state(args)

        if len(x.shape) < 2:
            x = x[jnp.newaxis, :]  # Wrap the training data in a new axis to create a vector

        mask = sliding_window_mask(x.shape[0], self.context_width)

        def scan_fn(state, _x):
            return self.cell(_x, state), None

        attention_output = self.attention(query=x, key_=x, value=x, key=args[-1], mask=mask)
        out, _ = lax.scan(scan_fn, initial_state, attention_output)

        return self.final_activation(self.linear(out) + self.bias)

    def get_initial_state(self, args) -> Array:
        if "initial_state" in args.keys():
            return args['initial_state']
        else:
            return jnp.zeros(self.hidden_size, )
