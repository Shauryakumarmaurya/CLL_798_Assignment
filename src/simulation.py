"""
Simulation runner with avalanche detection for the neuronal network model.

An avalanche is defined as a contiguous cascade of neuronal firings
initiated by external drive. The avalanche size is the total number of
neurons that fire, and the duration is the number of propagation rounds.
"""

import numpy as np
from dataclasses import dataclass, field
from .model import NeuronalNetwork


@dataclass
class SimulationResults:
    """Container for all simulation outputs."""
    avalanche_sizes: np.ndarray = field(default_factory=lambda: np.array([]))
    avalanche_durations: np.ndarray = field(default_factory=lambda: np.array([]))
    branching_ratios: np.ndarray = field(default_factory=lambda: np.array([]))
    firing_rates: np.ndarray = field(default_factory=lambda: np.array([]))
    raster_times: list = field(default_factory=list)
    raster_neurons: list = field(default_factory=list)
    mean_synaptic_efficacy: np.ndarray = field(default_factory=lambda: np.array([]))
    total_steps: int = 0
    warmup_steps: int = 0


def run_simulation(network, total_steps=500000, warmup_steps=50000,
                   record_raster_interval=None, verbose=True):
    """
    Run the full simulation and collect avalanche statistics.

    Parameters
    ----------
    network : NeuronalNetwork
        The neural network to simulate.
    total_steps : int
        Total number of time steps.
    warmup_steps : int
        Number of initial steps to discard (system needs time to reach SOC).
    record_raster_interval : tuple or None
        (start, end) time window for recording spike raster data.
        If None, records the last 5000 steps of the warmup-excluded period.
    verbose : bool
        Print progress updates.

    Returns
    -------
    results : SimulationResults
    """
    results = SimulationResults(total_steps=total_steps, warmup_steps=warmup_steps)

    avalanche_sizes = []
    avalanche_durations = []
    branching_ratios = []
    firing_rates = []
    mean_u = []
    raster_times = []
    raster_neurons = []

    if record_raster_interval is None:
        raster_start = total_steps - 5000
        raster_end = total_steps
    else:
        raster_start, raster_end = record_raster_interval

    report_interval = max(total_steps // 10, 1)

    for t in range(total_steps):
        # External Poisson drive
        external_input = network.rng.random(network.N) < network.h
        network.V += external_input.astype(np.float64) * network.V_th

        # Synaptic recovery
        network.u += (1.0 - network.u) / network.tau_r

        # Propagate avalanche
        total_fired, duration, n_initial, fired_indices, gen_sizes = network.propagate_avalanche()

        firing_rate = total_fired / network.N
        firing_rates.append(firing_rate)
        mean_u.append(network.u.mean())

        # Per-generation branching ratio: n_{g+1} / n_g averaged over generations
        if len(gen_sizes) >= 2:
            ratios = [gen_sizes[g+1] / gen_sizes[g]
                      for g in range(len(gen_sizes) - 1) if gen_sizes[g] > 0]
            if ratios:
                branching_ratios.append(np.mean(ratios))

        if t >= warmup_steps and total_fired > 0:
            avalanche_sizes.append(total_fired)
            avalanche_durations.append(duration)

        if raster_start <= t < raster_end and fired_indices.size > 0:
            for neuron_idx in fired_indices:
                raster_times.append(t)
                raster_neurons.append(neuron_idx)

        if verbose and (t + 1) % report_interval == 0:
            pct = 100 * (t + 1) / total_steps
            recent_sigma = np.nanmean(branching_ratios[-1000:]) if branching_ratios else 0
            print(f"  Step {t+1}/{total_steps} ({pct:.0f}%) | "
                  f"sigma={recent_sigma:.3f} | "
                  f"<u>={network.u.mean():.3f} | "
                  f"avalanches collected: {len(avalanche_sizes)}")

    results.avalanche_sizes = np.array(avalanche_sizes)
    results.avalanche_durations = np.array(avalanche_durations)
    results.branching_ratios = np.array(branching_ratios)
    results.firing_rates = np.array(firing_rates)
    results.raster_times = raster_times
    results.raster_neurons = raster_neurons
    results.mean_synaptic_efficacy = np.array(mean_u)

    if verbose:
        print(f"\nSimulation complete.")
        print(f"  Total avalanches: {len(avalanche_sizes)}")
        if len(avalanche_sizes) > 0:
            print(f"  Mean avalanche size: {np.mean(avalanche_sizes):.2f}")
            print(f"  Max avalanche size: {np.max(avalanche_sizes)}")
            print(f"  Mean branching ratio (last 10k): "
                  f"{np.nanmean(branching_ratios[-10000:]):.4f}")

    return results


def run_connectivity_sweep(N=1000, k_values=None, alpha=1.5, tau_r=500,
                           h=0.005, total_steps=200000, warmup_steps=30000,
                           rng=None, verbose=True):
    """
    Run simulations across different mean connectivities.

    Returns
    -------
    sweep_results : dict
        Maps each k to its SimulationResults.
    """
    if k_values is None:
        k_values = [5, 10, 20, 50]

    rng = rng or np.random.default_rng(42)
    sweep_results = {}

    for k in k_values:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Running simulation with k={k}")
            print(f"{'='*60}")

        net = NeuronalNetwork(N=N, k=k, alpha=alpha, tau_r=tau_r,
                              h=h, rng=np.random.default_rng(rng.integers(2**31)))
        results = run_simulation(net, total_steps=total_steps,
                                 warmup_steps=warmup_steps, verbose=verbose)
        sweep_results[k] = results

    return sweep_results


def run_topology_comparison(N=1000, k=10, alpha=1.5, tau_r=500,
                            h=0.005, total_steps=200000, warmup_steps=30000,
                            rng=None, verbose=True):
    """
    Compare avalanche statistics across different network topologies.

    Returns
    -------
    topo_results : dict
        Maps topology name to SimulationResults.
    """
    from .connectivity import erdos_renyi, barabasi_albert, watts_strogatz

    rng = rng or np.random.default_rng(42)
    topo_results = {}

    topologies = {
        'Erdos-Renyi': lambda: erdos_renyi(N, k, rng=np.random.default_rng(rng.integers(2**31))),
        'Barabasi-Albert': lambda: barabasi_albert(N, k // 2, rng=np.random.default_rng(rng.integers(2**31))),
        'Watts-Strogatz': lambda: watts_strogatz(N, k, p_rewire=0.1, rng=np.random.default_rng(rng.integers(2**31))),
    }

    for name, build_fn in topologies.items():
        if verbose:
            print(f"\n{'='*60}")
            print(f"Topology: {name}")
            print(f"{'='*60}")

        adj = build_fn()
        net = NeuronalNetwork(N=N, k=k, alpha=alpha, tau_r=tau_r,
                              h=h, adjacency=adj,
                              rng=np.random.default_rng(rng.integers(2**31)))
        results = run_simulation(net, total_steps=total_steps,
                                 warmup_steps=warmup_steps, verbose=verbose)
        topo_results[name] = results

    return topo_results
