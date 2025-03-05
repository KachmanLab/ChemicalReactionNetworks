import os
import glob  # For parsing dates in the string names
from typing import List
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_models(path: str, models: List[str], reaction_networks: List[str], save_dir: str):
    """
    Plot the results of the models.

    Args:
        path (str): The path to the models' results files.
        models (List[str]): The model names (should be contained in the path).
        reaction_networks (List[str]): The reaction networks considered.
        save_dir (str): The directory to save the output files in.

    Returns:
        None
    """
    species = [f"{chr(i)}" for i in np.arange(65, 90, 1, dtype=int)]

    for model in models:
        csv_folder = os.path.join(path, model, 'csvs')
        for rn in reaction_networks:
            ts_path = glob.glob(os.path.join(csv_folder, f"{model.split('_')[0]}_ts_test_{rn}*.csv"))[0]
            ys_test_path = glob.glob(os.path.join(csv_folder, f"{model.split('_')[0]}_ys_test_{rn}*.csv"))[0]
            ts_train_path = glob.glob(os.path.join(csv_folder, f"{model.split('_')[0]}_ts_train_{rn}*.csv"))[0]
            xs_train_path = glob.glob(os.path.join(csv_folder, f"{model.split('_')[0]}_xs_train_{rn}*.csv"))[0]
            nn_y_path = glob.glob(os.path.join(csv_folder, f"{model.split('_')[0]}_nn_y_{rn}*.csv"))[0]
            model_y_path = glob.glob(os.path.join(csv_folder, f"{model.split('_')[0]}_model_y_{rn}*.csv"))[0]

            ts = pd.read_csv(ts_path, index_col=0).to_numpy()
            ys_test = pd.read_csv(ys_test_path, index_col=0).to_numpy()
            ts_train = pd.read_csv(ts_train_path, index_col=0).to_numpy()
            xs_train = pd.read_csv(xs_train_path, index_col=0).to_numpy()
            nn_y = pd.read_csv(nn_y_path, index_col=0).to_numpy()
            model_y = pd.read_csv(model_y_path, index_col=0).to_numpy()

            n_cols = 3 if model_y.shape[-1] % 3 == 0 else min(2, model_y.shape[-1])
            n_rows = model_y.shape[-1] // 2

            fig, axes = plt.subplots(n_rows, n_cols, sharex="col", figsize=(2.5 * n_cols, 2 * n_rows))

            axes = axes[np.newaxis, :] if n_rows == 1 else axes

            if model_y.shape[-1] != 3:
                # Results
                for row in range(n_rows):
                    for col in range(n_cols):
                        i = n_cols * row + col
                        axes[row, col].plot(ts, ys_test[:, i], color='dodgerblue', label='Ground truth')
                        axes[row, col].plot(ts, model_y[:, i], color='crimson', linestyle='--', label='Prediction')
                        axes[row, col].grid()

                        axes[row, col].set_title(f"Species {species[i]}")

                handles, labels = axes[0, 0].get_legend_handles_labels()
                unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]

                fig.supxlabel("Time [A.U.]", x=0.5)
                fig.supylabel("Concentration [A.U.]")

                fig.tight_layout()
                fig.subplots_adjust(bottom=0.4 / n_rows)

                fig.legend(*zip(*unique), loc='lower right')
                fig.savefig(rf'{save_dir}/{model}_{rn}.pdf')
                plt.close(fig)

                fig, axes = plt.subplots(n_rows, n_cols, sharex="col", figsize=(2.5 * n_cols, 2 * n_rows))

                axes = axes[np.newaxis, :] if n_rows == 1 else axes

                # NN contribution
                for row in range(n_rows):
                    for col in range(n_cols):
                        i = n_cols * row + col
                        axes[row, col].plot(ts, nn_y[:, i], color='tab:green', label='Ground truth')
                        axes[row, col].grid()

                        axes[row, col].set_title(f"Species {species[i]}")

                fig.supxlabel("Time [A.U.]", x=0.5)
                # fig.supylabel("Neural network\ncontribution [A.U.]", rotation=90)
                fig.supylabel(r"$\frac{df_θ}{dt}$", rotation=0)
                fig.tight_layout()

                fig.savefig(rf'{save_dir}/{model}_{rn}_nn_contribution.pdf', )
                plt.close(fig)

            else:
                fig, ax_dict = plt.subplot_mosaic([[species[0], species[1]], [species[2], 'BLANK']],
                                                  empty_sentinel="BLANK", figsize=(2.5 * 2, 2 * 2))

                # Results
                for i, s in enumerate(species[:ys_test.shape[-1]]):
                    ax_dict[s].plot(ts, ys_test[:, i], color='dodgerblue', label='Ground truth')
                    ax_dict[s].plot(ts, model_y[:, i], color='crimson', linestyle='--', label='Prediction')
                    ax_dict[s].grid()

                    ax_dict[s].set_title(f"Species {s}")

                handles, labels = ax_dict[species[0]].get_legend_handles_labels()

                fig.supxlabel("Time [A.U.]", x=0.5)
                fig.supylabel("Concentration [A.U.]")

                fig.tight_layout()
                unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
                fig.legend(*zip(*unique), loc='lower right')

                fig.savefig(rf'{save_dir}/{model}_{rn}.pdf')
                plt.close(fig)

                fig, ax_dict = plt.subplot_mosaic([[species[0], species[1]], [species[2], 'BLANK']],
                                                  empty_sentinel="BLANK", figsize=(2.5 * 2, 2 * 2))

                # NN contribution
                # Results
                for i, s in enumerate(species[:ys_test.shape[-1]]):
                    ax_dict[s].plot(ts, nn_y[:, i], color='tab:green', label='Ground truth')
                    ax_dict[s].grid()

                    ax_dict[s].set_title(f"Species {s}")

                fig.supxlabel("Time [A.U.]", x=0.5)
                # fig.supylabel("Neural network\ncontribution [A.U.]", rotation=90)
                fig.supylabel(r"$\frac{df_θ}{dt}$", rotation=0)
                fig.tight_layout()

                fig.savefig(rf'{save_dir}/{model}_{rn}_nn_contribution.pdf')
                plt.close(fig)


if __name__ == '__main__':
    save_directory = r"./paper_figures_synthetic"
    Path(save_directory).mkdir(parents=True, exist_ok=True)
    result_dir = r'C:/Users/Racemuis/Documents/school/m data science/thesis/paper_results'
    models = ["MLP_poisson", "LSTM_poisson"]
    reaction_networks = ['bottleneck', 'Brusselator', 'decaying_Brusselator', 'missing_dynamics', 'open_system']
    plot_models(result_dir, models, reaction_networks, save_dir=save_directory)
