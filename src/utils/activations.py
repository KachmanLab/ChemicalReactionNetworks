from typing import Callable
import jax.nn as jnn
import jax.numpy as jnp


def strong_leaky_relu(x: jnp.ndarray) -> jnp.ndarray:
    """
    Implements a strong leaky ReLU.

    Args:
        x (jnp.ndarray): The input data.

    Returns:
        jnp.ndarray: The nonlinear output.
    """
    return jnn.leaky_relu(x, negative_slope=0.1)


def weak_leaky_relu(x: jnp.ndarray) -> jnp.ndarray:
    """
    Implements a weak leaky ReLU.

    Args:
        x (jnp.ndarray): The input data.

    Returns:
        jnp.ndarray: The nonlinear output.
    """
    return jnn.leaky_relu(x, negative_slope=0.01)


def activation_function_builder(activation_str: str) -> Callable:
    """
    Activation function builder that adds the "strong_leaky_relu", "weak_leaky_relu" and the "identity" activation to
    diffrax in a facade-like pattern.

    Args:
        activation_str (str): The activation function to call. Should be a diffrax activation function or
            strong_leaky_relu", "weak_leaky_relu" or the "identity".

    Returns:
        Callable: The activation function.
    """
    if activation_str == "strong_leaky_relu":
        return strong_leaky_relu
    if activation_str == "weak_leaky_relu":
        return weak_leaky_relu
    if activation_str == "identity":
        return lambda x: x

    return getattr(jnn, activation_str)
