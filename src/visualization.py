"""
Visualization functions for the neuronal avalanche simulation.

Produces publication-quality plots for avalanche distributions,
raster plots, branching ratio convergence, and connectivity effects.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from .analysis import fit_power_law, log_binned_pdf, compute_scaling_relation

sns.set_theme(style='whitegrid', context='paper', font_scale=1.2)
FIGDIR = 'report/figures'


def plot_avalanche_size_distribution(sizes, ax=None, save_path=None, label=None,
                                    color=None, show_fit=True):
    """Plot avalanche size distribution on log-log axes with power-law fit."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))

    bin_centers, pdf = log_binned_pdf(sizes, num_bins=30)
    kwargs = {}
    if label:
        kwargs['label'] = label
    if color:
        kwargs['color'] = color

    ax.scatter(bin_centers, pdf, s=30, zorder=3, **kwargs)

    if show_fit:
        fit = fit_power_law(sizes)
        if not np.isnan(fit['alpha']):
            xmin = fit['xmin']
            alpha = fit['alpha']
            valid = bin_centers >= xmin
            if valid.any():
                x_fit = bin_centers[valid]
                y_fit = pdf[valid][0] * (x_fit / x_fit[0]) ** (-(alpha - 1))
                fit_label = f"$\\alpha = {alpha:.2f}$"
                ax.plot(x_fit, y_fit, '--', color=color or 'red',
                        linewidth=2, label=fit_label, zorder=2)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Avalanche size $s$')
    ax.set_ylabel('$P(s)$')
    ax.set_title('Avalanche Size Distribution')
    ax.legend()

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return ax


def plot_avalanche_duration_distribution(durations, ax=None, save_path=None,
                                         label=None, color=None, show_fit=True):
    """Plot avalanche duration distribution on log-log axes."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))

    bin_centers, pdf = log_binned_pdf(durations, num_bins=25)
    kwargs = {}
    if label:
        kwargs['label'] = label
    if color:
        kwargs['color'] = color

    ax.scatter(bin_centers, pdf, s=30, zorder=3, **kwargs)

    if show_fit:
        fit = fit_power_law(durations)
        if not np.isnan(fit['alpha']):
            xmin = fit['xmin']
            alpha = fit['alpha']
            valid = bin_centers >= xmin
            if valid.any():
                x_fit = bin_centers[valid]
                y_fit = pdf[valid][0] * (x_fit / x_fit[0]) ** (-(alpha - 1))
                fit_label = f"$\\alpha = {alpha:.2f}$"
                ax.plot(x_fit, y_fit, '--', color=color or 'red',
                        linewidth=2, label=fit_label, zorder=2)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Avalanche duration $T$')
    ax.set_ylabel('$P(T)$')
    ax.set_title('Avalanche Duration Distribution')
    ax.legend()

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return ax


def plot_scaling_relation(sizes, durations, ax=None, save_path=None):
    """Plot mean avalanche size vs duration to verify the scaling relation."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))

    scaling = compute_scaling_relation(sizes, durations)
    T = scaling['unique_durations']
    mean_s = scaling['mean_sizes']
    counts = scaling['counts']

    valid = counts >= 5
    ax.scatter(T[valid], mean_s[valid], s=30, color='steelblue', zorder=3)

    if not np.isnan(scaling['gamma']):
        T_fit = T[(T > 1) & valid]
        if len(T_fit) > 0:
            s_fit = 10 ** (scaling['gamma'] * np.log10(T_fit) +
                          np.log10(mean_s[valid][T[valid] > 1][0]) -
                          scaling['gamma'] * np.log10(T_fit[0]))
            ax.plot(T_fit, s_fit, '--r', linewidth=2,
                    label=f"$\\gamma = {scaling['gamma']:.2f} \\pm {scaling['gamma_err']:.2f}$"
                          f"\n$R^2 = {scaling['r_squared']:.3f}$")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Avalanche duration $T$')
    ax.set_ylabel(r'$\langle s \rangle (T)$')
    ax.set_title('Size-Duration Scaling')
    ax.legend()

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return ax


def plot_branching_ratio(branching_ratios, window=1000, ax=None, save_path=None):
    """Plot the branching ratio convergence over time."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3))

    br = np.array(branching_ratios, dtype=float)
    br = br[np.isfinite(br)]

    if len(br) > window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(br, kernel, mode='valid')
        x = np.arange(len(smoothed))
        ax.plot(x, smoothed, color='steelblue', linewidth=1)
    else:
        ax.plot(br, color='steelblue', linewidth=1)

    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5,
               label='Critical ($\\sigma = 1$)')
    ax.set_xlabel('Time step')
    ax.set_ylabel('Branching ratio $\\sigma$')
    ax.set_title('Branching Ratio Convergence')
    ax.legend()
    ax.set_ylim(0, 3)

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return ax


def plot_raster(raster_times, raster_neurons, N=None, ax=None, save_path=None):
    """Plot a spike raster plot showing neuronal activity."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))

    if len(raster_times) == 0:
        ax.text(0.5, 0.5, 'No spikes recorded', transform=ax.transAxes,
                ha='center', va='center')
        return ax

    times = np.array(raster_times)
    neurons = np.array(raster_neurons)

    ax.scatter(times, neurons, s=0.3, color='black', alpha=0.5, rasterized=True)
    ax.set_xlabel('Time step')
    ax.set_ylabel('Neuron index')
    ax.set_title('Spike Raster Plot')

    if N:
        ax.set_ylim(-0.5, N - 0.5)

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return ax


def plot_synaptic_efficacy(mean_u, ax=None, save_path=None):
    """Plot mean synaptic efficacy over time."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3))

    # Subsample for plotting efficiency
    u = np.array(mean_u)
    if len(u) > 10000:
        step = len(u) // 10000
        u = u[::step]

    ax.plot(u, color='darkorange', linewidth=0.8)
    ax.set_xlabel('Time step')
    ax.set_ylabel(r'$\langle u \rangle$')
    ax.set_title('Mean Synaptic Efficacy')

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return ax


def plot_summary_figure(results, network_N=1000, save_path=None):
    """Create a 2x3 summary figure with all key results."""
    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.35)

    # (a) Raster plot
    ax1 = fig.add_subplot(gs[0, :])
    plot_raster(results.raster_times, results.raster_neurons, N=network_N, ax=ax1)
    ax1.set_title('(a) Spike Raster Plot')

    # (b) Avalanche size distribution
    ax2 = fig.add_subplot(gs[1, 0])
    plot_avalanche_size_distribution(results.avalanche_sizes, ax=ax2)
    ax2.set_title('(b) Size Distribution')

    # (c) Avalanche duration distribution
    ax3 = fig.add_subplot(gs[1, 1])
    plot_avalanche_duration_distribution(results.avalanche_durations, ax=ax3)
    ax3.set_title('(c) Duration Distribution')

    # (d) Scaling relation
    ax4 = fig.add_subplot(gs[1, 2])
    plot_scaling_relation(results.avalanche_sizes, results.avalanche_durations, ax=ax4)
    ax4.set_title('(d) Size-Duration Scaling')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_connectivity_comparison(sweep_results, save_path=None):
    """
    Plot avalanche size distributions for different mean connectivities k.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = sns.color_palette('viridis', len(sweep_results))

    for (k, results), color in zip(sorted(sweep_results.items()), colors):
        if len(results.avalanche_sizes) > 0:
            plot_avalanche_size_distribution(
                results.avalanche_sizes, ax=axes[0],
                label=f'k={k}', color=color, show_fit=False)
        if len(results.avalanche_durations) > 0:
            plot_avalanche_duration_distribution(
                results.avalanche_durations, ax=axes[1],
                label=f'k={k}', color=color, show_fit=False)

    axes[0].set_title('Size Distribution vs Connectivity')
    axes[1].set_title('Duration Distribution vs Connectivity')

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_topology_comparison(topo_results, save_path=None):
    """
    Plot avalanche size distributions for different network topologies.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = sns.color_palette('Set2', len(topo_results))

    for (name, results), color in zip(topo_results.items(), colors):
        if len(results.avalanche_sizes) > 0:
            plot_avalanche_size_distribution(
                results.avalanche_sizes, ax=axes[0],
                label=name, color=color, show_fit=False)
        if len(results.avalanche_durations) > 0:
            plot_avalanche_duration_distribution(
                results.avalanche_durations, ax=axes[1],
                label=name, color=color, show_fit=False)

    axes[0].set_title('Size Distribution vs Topology')
    axes[1].set_title('Duration Distribution vs Topology')

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig
