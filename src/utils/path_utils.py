import os
from pathlib import Path
from typing import Union

import numpy as np
import jax.numpy as jnp


def manage_folders(depth: int, k1_loc: float, k1_scale: float, k2_loc: float, k2_scale: float, width: int):
    """
    Create a folder structure as follows:
    ./
    ├──results/
    │   └── l1_<k1_loc>_s1_<k1_scale>_l2_<k2_loc>_s2_<k2_scale>/
    └──figures/
       └── l1_<k1_loc>_s1_<k1_scale>_l2_<k2_loc>_s2_<k2_scale>/

    :param depth: the network depth
    :param k1_loc: the mean of the Gaussian where k1 is sampled from
    :param k1_scale: the standard deviation of the Gaussian where k1 is sampled from
    :param k2_loc: the mean of the Gaussian where k2 is sampled from
    :param k2_scale: the standard deviation of the Gaussian where k2 is sampled from
    :param width: the width of the network
    :return: the string l1_<k1_loc>_s1_<k1_scale>_l2_<k2_loc>_s2_<k2_scale>
    """
    network_specs_str = f"width{width}_depth{depth}"
    data_specs_str = (
            "l1_"
            + f"{k1_loc:.2f}".replace(".", "")
            + "_s1_"
            + f"{k1_scale:.2f}".replace(".", "")
            + "_l2_"
            + f"{k2_loc:.2f}".replace(".", "")
            + "_s2_"
            + f"{k2_scale:.2f}".replace(".", "")
    )
    sub_folder = os.path.join(data_specs_str, network_specs_str)
    Path(os.path.join(r"../../figures", sub_folder)).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(r"../../results", sub_folder)).mkdir(parents=True, exist_ok=True)
    return sub_folder


def write_out(filename: str, tuples: Union[jnp.ndarray, np.ndarray], max_tuples: Union[int, float]):
    """
    Write the `tuples` to a(n existing) csv file.

    :param filename: The path to the csv file.
    :param tuples: A jnp array with (k1, k2) tuples.
    :param max_tuples: The maximal number of tuples in the file
    :return: None
    """
    trailing_commas = "," * (int(max_tuples) - len(tuples))
    with open(filename, mode="a") as f:
        f.write("".join([f"{tup}," if i < tuples.shape[0] - 1 else f"{tup}" for i, tup in enumerate(tuples)]))
        f.write(trailing_commas)
        f.write("\n")
