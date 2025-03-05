import numpy as np
import matplotlib.pyplot as plt

from plot_functions import plot_phase_diagram, truncate_colormap


def main():
    plt.rcParams.update({'font.size': 14})

    # Create custom cmap
    red_yellow_green = truncate_colormap(plt.get_cmap('nipy_spectral'), 0.50, 0.95)

    # Diagram path
    path = './phase_diagram/data/FFT_phase_diagram_{}'

    # Models
    ODEs = ["nODE", "nODE_half", "ODE"]

    # Parameters
    vmin = 0
    vmax = 6

    # Load the data
    phases = [np.load(path.format(ode + ".npy")) for ode in ODEs]

    # Plot results
    for phase, ode in zip(phases, ODEs):
        if ode == "nODE_half":
            fig, ax, bar = plot_phase_diagram(phase, red_yellow_green, vmin, vmax, plot_cbar=False,
                                              show_experiments=True, legend=True)
        else:
            fig, ax, bar = plot_phase_diagram(phase, red_yellow_green, vmin, vmax, plot_cbar=False,
                                              show_experiments=True)

        ax.grid()
        fig.savefig(path.format(ode + ".pdf"), bbox_inches='tight')

    # Create colorbar
    fig, ax = plt.subplots(figsize=(2, 1))
    cbar = fig.colorbar(bar, ax=ax, orientation="horizontal", cmap=red_yellow_green, label="Period (h)",
                        ticks=np.arange(vmin, vmax + 1))
    if vmin >= 0:
        cbar.ax.set_xticklabels([str(i) for i in range(vmin, vmax)] + [f"≥ {vmax}"])
    ax.remove()
    plt.savefig(path.format("colorbar" + ".pdf"), bbox_inches='tight', )

    # Plot difference results ["nODE", "nODE_half", "ODE"]
    blues = truncate_colormap(plt.get_cmap('Blues'), 0.30, 1)
    reds = truncate_colormap(plt.get_cmap('Reds'), 0.2, 0.7).reversed()

    # nODE-ODE  vmin=0, vmax=0.8,
    fig, ax = plot_phase_diagram(phases[0] - phases[2], blues, vmin=0, vmax=0.8, plot_cbar=True)
    ax.grid()
    fig.savefig(path.format("nODE_minus_ODE" + ".pdf"), bbox_inches='tight')

    fig, ax = plot_phase_diagram((phases[2]), blues, plot_cbar=True, show_experiments=True)
    ax.imshow(phases[0].T, origin='lower', cmap=reds, extent=[0, 0.25, 0, 2.5], aspect='auto', vmin=0,
              vmax=6, alpha=0.5)
    ax.grid()
    fig.savefig(path.format("checkplot" + ".pdf"), bbox_inches='tight')

    # nODE_half - nODE
    fig, ax = plot_phase_diagram(phases[1] - phases[0], blues, vmin=0, vmax=0.8, plot_cbar=True)
    ax.grid()
    fig.savefig(path.format("nODE_half_minus_nODE" + ".pdf"), bbox_inches='tight')

    # nODE - nODE_half
    fig, ax = plot_phase_diagram(phases[0] - phases[1], reds, vmin=-0.8, vmax=0, plot_cbar=True)
    ax.grid()
    fig.savefig(path.format("nODE_minus_nODE_half" + ".pdf"), bbox_inches='tight')

    # nODE_half - ODE
    fig, ax = plot_phase_diagram(phases[1] - phases[2], blues, vmin=0, vmax=0.8, plot_cbar=True)
    ax.grid()
    fig.savefig(path.format("nODE_half_minus_ODE" + ".pdf"), bbox_inches='tight')


if __name__ == '__main__':
    main()
