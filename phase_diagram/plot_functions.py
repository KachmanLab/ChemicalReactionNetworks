import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.ticker import FormatStrFormatter


def main():
    # Create custom cmap
    red_yellow_green = truncate_colormap(plt.get_cmap('nipy_spectral'), 0.50, 0.95)

    # Load the data
    phase = np.load('./phase_diagram/data/FFT_phase_diagram_nODE.npy')

    # Plot phase diagram
    plot_phase_diagram(phase, red_yellow_green)

    plt.tight_layout()
    plt.show()


def truncate_colormap(cmap, minval: float = 0.0, maxval: float = 1.0, n: int = 100):
    """
    Truncate an existing colormap to extract specific colours.
    Retrieved from: https://stackoverflow.com/questions/18926031/how-to-extract-a-subset-of-a-colormap-as-a-new-colormap
                    -in-matplotlib
    Args:
        cmap (plt colormap): An existing colourmap to truncate.
        minval (float): The lower bound of the truncated colormap.
        maxval (float): The upper bound of the truncated colormap.
        n (int): The number of steps within the new colormap.

    Returns:
        colourmap: The truncated colormap
    """
    new_cmap = colors.LinearSegmentedColormap.from_list(
        'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap.name, a=minval, b=maxval),
        cmap(np.linspace(minval, maxval, n)))
    return new_cmap


def plot_phase_diagram(phase, cmap, vmin: float = None, vmax: float = None, plot_cbar: bool = True,
                       show_experiments: bool = False, legend: bool = False):
    """
    Plot the phase diagram.

    Args:
        phase (np.ndarray): The phase diagram.
        cmap (plt colormap): A matplolib colourmap.
        vmin (float): The lower bound of the colourmap.
        vmax (float): The upper bound of the colourmap.
        plot_cbar (bool): True if the colourbar needs to be included in the plot. If false, the colourbar is returned.
        show_experiments (bool): True if the experimental observations need to be included in the plot.
        legend (bool): True to include a legend in the plot.

    Returns:
        fig, ax if plot_cbar is True
        fig, ax, bar if plot_cbar is False.
    """
    # Remove the zeros from the plotting pane
    phase[phase == 0.0] = np.nan

    # Create phase diagram (Heads-up: naturally, interpolation smoothens subtle changes in the period)
    figsize = (4, 4) if plot_cbar else (4, 3)
    fig, ax = plt.subplots(figsize=figsize)
    bar = ax.imshow(phase.T, origin='lower', cmap=cmap,  # interpolation='bilinear',
                    extent=[0, 0.25, 0, 2.5], aspect='auto', vmin=vmin, vmax=vmax)

    if plot_cbar:
        ticks = None if vmin is None or vmax is None else np.linspace(vmin, vmax, 5)
        cbar = fig.colorbar(bar, orientation="horizontal", label="Period (h)", ticks=ticks, pad=0.2)
        if vmin is not None and vmin >= 0:
            cbar.ax.set_xticklabels([f"{i:.1f}" for i in np.linspace(vmin, vmax, 5)][:-1] + [f"≥ {vmax}"])
        elif vmin is not None:
            cbar.ax.set_xticklabels([f"≤ {vmin}"] + [f"{i:.1f}" for i in np.linspace(vmin, vmax, 5)][1:])

    if show_experiments:
        # (80e-3, 1.8), (100e-3, 1.4), (100e-3, 2.2)
        # decaying (120e-3, 1.8), (100e-3, 1)
        plt.scatter([80e-3, 100e-3, 100e-3], [1.8, 1.4, 2.2], marker='s', c='black', label="Sustained oscillations")
        plt.scatter([120e-3, 100e-3], [1.8, 1], marker='s', facecolors='none', edgecolors='black',
                    label="Dampened oscillations")
        if legend:
            ax.legend(title="Experimental observations", fontsize=8, loc="lower right", title_fontsize=9)

    # Format the axes
    ax.set_xlabel("[Fmoc-piperidine] (M)")
    ax.set_ylabel("[Phenyl acetate] (M)")

    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    # Hide the right and top axis spines
    ax.spines[['right', 'top']].set_visible(False)

    if plot_cbar:
        return fig, ax
    else:
        return fig, ax, bar


if __name__ == '__main__':
    main()
