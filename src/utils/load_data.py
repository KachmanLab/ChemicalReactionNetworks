import os
import warnings
import unittest

import numpy as np
import matplotlib.pyplot as plt

from src.data.ReactionWrapper import ReactionWrapper
from src.data.experimental import parse_and_bootstrap_data, load_phase_experiments
from src.data.vector_field import OscillatingAminocatalysis


def visualise_interpolation(path: str, reaction: ReactionWrapper, multiplier: int) -> None:
    """
    Plot the true and interpolated data to verify the interpolation of the measurements.

    Args:
        path (str): The path to the folder "Flow Oscillation Experiments" - retrievable from
            https://www.nature.com/articles/s41586-023-06310-2#Sec3
        reaction (ReactionWrapper): The vector field associated with the experiment.
        multiplier (int): The multiplier to scale the temporal axis with. This multiplier is used to make it easier to
            solve the stiff chemical kinetics.

    Returns:
        None
    """
    # Extract the experimental folders from the root
    experiments = [f.path for f in os.scandir(path) if f.is_dir()]

    ncols = len(experiments) // 2
    fig, axes = plt.subplots(2, ncols, sharey='all', sharex='all')

    for i, exp in enumerate(experiments):
        ax = axes[i // ncols, i % ncols]

        data_files = [f.path for f in os.scandir(exp) if str(f.path).endswith('.txt')]

        if len(data_files) != 1:
            warnings.warn(f"Found more than one data file for experiment {exp}.", category=ResourceWarning)

        df_txt = data_files[0]

        ts_train, ts_val, xs_train, xs_val, flow = parse_and_bootstrap_data(df_txt, reaction, multiplier, 30, 1,
                                                                            False, 0.0)

        ax.plot(ts_val[0] * 24, xs_val[0], color='tab:blue', label='measurements')
        ts_train, ts_val, xs_train, xs_val, flow = parse_and_bootstrap_data(df_txt, reaction, multiplier, 30, 1,
                                                                            True, 0.0)

        ax.plot(ts_val[0] * 24, xs_val[0], '--', color='tab:orange', label='interpolated')
        ax.grid()

    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
    axes[0, 0].legend(*zip(*unique))
    fig.supxlabel("Time (hour)")
    fig.supylabel("Concentration (scaled)")
    plt.show()


class TestBootstrapMethods(unittest.TestCase):
    def setUp(self):
        self.path = r'C:\Users\Racemuis\Documents\phd\paper_chemical_odes\Flow Oscillation Experiments'
        self.reaction = OscillatingAminocatalysis()
        self.multiplier = 60 * 60 * 24  # day
        self.multi_size = 30

        self.ts_multi, self.ts_one, self.xs_multi, self.xs_one, _, _ = load_phase_experiments(self.path,
                                                                                              self.reaction,
                                                                                              self.multi_size,
                                                                                              1,
                                                                                              self.multiplier)

    def test_timings(self):
        for exp in self.ts_one:
            np.testing.assert_array_equal(exp, self.ts_one[0], "Incorrect interpolation timings.")

        visualise_interpolation(self.path, self.reaction, self.multiplier)

    def test_lengths(self):
        multi_size = self.multi_size * self.ts_one.shape[0]
        single_size = self.ts_one.shape[0]
        self.assertEqual(self.ts_multi.shape[0], multi_size, "Incorrect bootstrapping size (train).")
        self.assertEqual(self.xs_multi.shape[0], multi_size, "Incorrect bootstrapping size (train).")
        self.assertEqual(self.xs_one.shape[0], single_size, "Incorrect bootstrapping size (validation).")
        self.assertEqual(self.ts_one.shape[0], single_size, "Incorrect bootstrapping size (validation).")

        self.assertEqual(self.xs_multi.shape[-1], self.reaction.n_species, "Incorrect number of species (train)")
        self.assertEqual(self.xs_one.shape[-1], self.reaction.n_species, "Incorrect number of species (validation)")

    def test_n_experiments(self):
        self.assertEqual(self.ts_one.shape[0], 6,
                         f"Incorrect number of experiments found (expected 6, found {self.ts_one.shape[0]})")


if __name__ == '__main__':
    unittest.main(verbosity=2)
