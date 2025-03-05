# 🐎 Getting started

This markdown file aims to provide the reader with examples on how to get started with:

- Setting up a python environment to work with the code from this repository;
- Generating data that mimics a chemical reaction;
- Setting up and training a neural ordinary differential equation (ODE);

## Installation

An appropriate python environment can be installed from [`requirements.txt`](requirements.txt) using Anaconda,

```commandline
(base) C:\path\to\ChemicalReactionNetworks> conda activate your_condaenv
(your_condaenv) C:\path\to\ChemicalReactionNetworks> pip install -r requirements.txt
```

or venv

```commandline
(base) C:\path\to\ChemicalReactionNetworks> source your_virtualenv/bin/activavate
(your_virtualenv) C:\path\to\ChemicalReactionNetworks> pip install -r requirements.txt
```

This installs an environment where the CPU version of [`jax`](https://jax.readthedocs.io/en/latest/index.html) is
installed. _Note_: Thus far, this setup has only been
tested on a
Windows machine.

## Building a dataset

Data can be generated with the function `build_dataset(...)`
from [`ChemicalReactionNetworks/data/general.py`](src/data/general.py).

The data are generated according to the specifications that are stored in
a [`ReactionWrapper`](src/data/ReactionWrapper.py) object. The latter object
is nothing more than a fancy dictionary that lists the vector field, initial concentrations, reaction rates and the
timeframe of the reaction.

Each data**point** describes `t` measurements of `n_species` chemical species over time (thus, a data point is
a `t x n_species` matrix). A data**set** consists out of `size` data points. As such, a dataset has a shape
of `(size, t, n_species)`.

The data can be superimposed with three types of noise:

1. The initial concentrations of the chemical species are drawn from a uniform distribution (specified in the
   associated [`ReactionWrapper`](src/data/ReqctionWrapper.py)).
2. The different reaction rates $k_i$ from the chemical reactions are drawn from a normal distribution, whereof the
   locations and scales are provided to `build_dataset(...)`.
3. The modelled concentrations (measurements) can be superimposed by Gaussian or Poisson noise. This noise type is also
   passed on to `build_dataset(...)`.

To provide an example, let's build a dataset of 64 data points that describes a Brusselator reaction with `a=1`
and `b=3`, where each
reaction rate coefficient $k_i \sim \mathcal{N}(1, 0.1) \forall i$. Furthermore, the measurements are superimposed with
Gaussian noise with a scale of $\sigma = 0.05$.

```python
import jax.random as jrandom
from src.data import vector_field, build_dataset

# Create a jax random key
key = jrandom.PRNGKey(42)

# Data parameters
reaction = vector_field.Brusselator(a=1, b=2, k_scale=0.1)

# Noise parameters
noise_dict = {'noise_type': "Gaussian",
              'noise_scale': 0.05,
              'time_fraction': 1.0,
              'sample_fraction': 1.0}

# Specify a Gaussian prior on the reaction rates of the form [(loc, scale), (loc, scale), ...]
k_prior_train = list(zip(reaction.loc_k, [reaction.k_scale] * len(reaction.loc_k)))

# Build the dataset :)
ts, xs, ys = build_dataset(64, reaction, k_prior_train, **noise_dict, key=key, seed=42)
```

The function `build_dataset(...)` returns the triple `ts, xs, ys`, which respectively are the array of timepoints (of
shape `(size, t)`). The noisy training data (of shape `(size, t, n_species)`) and the noiseless training data (of
shape `(size, t, n_species)`).

## Setting up and training a neural ordinary differential equation (ODE)

### Setting up the neural ODE

The default neural ODE (that includes a theoretical model) requires an input/output size, width, depth, vector field (
theoretical model) and a jax key. The depth specifies the number of
layers of the neural network within the ODE, excluding the output layer. The width determines the number of neurons per
layer. The default network architecture includes a normalization layer as the first layer of the network. Dropout, which
is applied to each layer is optional, and can be activated by setting the parameter `0.0 < dropout_rate <= 1.0`.

```python
from src.models import UDE

...
UDE(data_size, width_size, depth, key=model_key, function=reaction.modelled_vector_field, args=args)
```

The `args` that are provided to the model include the possible arguments of the `modelled_vector_field` of the chemical
reaction (e.g., the reaction rates that are estimated from the data). Currently, the arguments are estimated
using `scipy.minimize()`.

### Training the neural ODE

The neural ODE is trained by computing the gradients over the mean-squared error (MSE) using `jax`. An example training
loop is provided in the files [`michaelis_menten_neural_ODE.py`](train_files/synthetic/michaelis_menten_neural_ODE.py)
and [`michaelis_menten_UDE.py`](train_files/synthetic/michaelis_menten_UDE.py).

### Bonus: the training shortcut

The code described has been dumped in a higher-level interface: the function `train(...)`. This function takes a model
configuration, the data configuration that we saw before and
a [`ReactionWrapper`](src/data/ReactionWrapper.py). Next, the function starts a simple
training loop.

```python
from sweep import train
from src.data import vector_field

import jax.config

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)  # Needed for high precision in the solver

# Model & training parameters
run_config = {
   "solver": "Tsit5",
   "length_strategy": (1,),
   "steps_strategy": (800,),
   "lr_strategy": (3e-3,),
   "optimizer": 'adabelief',
   "batch_size": 32,
   "n_hidden_layers": 2,
   "layer_size": 64,
   'activation': 'strong_leaky_relu',
   "train_size": 100,
   "val_size": 10,
   "dropout_rate": 0.0,
   "test_size": 10,
   "network": "MLP",
   "series_length": 'single'
}

# Data parameters
reaction = vector_field.Brusselator(a=1, b=2, k_scale=0.1)

# Noise parameters
noise_dict = {'noise_type': "Gaussian",
              'noise_scale': 0.05,
              'time_fraction': 0.5,
              'sample_fraction': 0.7}

# Run training loop
_ = train(run_config, reaction, noise_dict, enable_wandb=False)
```

## More examples

The current directory holds more examples with a similar setup. It can be interesting to have a look at the different
reactions that are modelled in the
files `missing_dynamics.py`, `open_system.py`, `brusselator.py`
and `decaying_brusselator.py` Note that these examples should be run from
the `ChemicalReactionNetworks` folder, thus for example by running

```shell
...\ChemicalReactionNetworks> python train_files/synthetic/brusselator.py
```