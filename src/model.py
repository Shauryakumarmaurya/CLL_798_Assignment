"""
Integrate-and-fire neural network with short-term synaptic depression.

Implements the Levina-Herrmann-Geisel (2007) model that self-organizes
to a critical state through the interplay of synaptic depression and recovery.

All cascade propagation is vectorized using sparse matrix operations.
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, diags


class NeuronalNetwork:
    """
    Network of integrate-and-fire neurons with dynamic synapses.

    Each neuron accumulates membrane potential from external Poisson drive
    and synaptic input. When a neuron's potential exceeds threshold, it fires
    and transmits a fraction of its synaptic resources to postsynaptic targets.
    Synaptic efficacy depresses upon use and recovers exponentially.
    """

    def __init__(self, N=1000, k=10, alpha=1.5, tau_r=500,
                 h=0.005, V_th=1.0, adjacency=None, rng=None):
        """
        Parameters
        ----------
        N : int
            Number of neurons.
        k : int
            Mean out-degree (used if adjacency is None).
        alpha : float
            Total synaptic coupling strength.
        tau_r : float
            Synaptic recovery time constant (time steps).
        h : float
            External Poisson drive rate per neuron per time step.
        V_th : float
            Firing threshold for membrane potential.
        adjacency : sparse matrix or None
            If provided, used as the connectivity matrix (NxN, entry [i,j]=1
            means neuron i projects to neuron j). If None, an Erdos-Renyi
            directed random graph is generated.
        rng : np.random.Generator or None
            Random number generator for reproducibility.
        """
        self.N = N
        self.k = k
        self.alpha = alpha
        self.tau_r = tau_r
        self.h = h
        self.V_th = V_th
        self.rng = rng or np.random.default_rng()

        if adjacency is not None:
            self.adj = csr_matrix(adjacency)
            self.N = self.adj.shape[0]
        else:
            self.adj = self._build_erdos_renyi()

        # Precompute the transpose for fast postsynaptic updates
        # adj_T[j, i] = adj[i, j], so adj_T.dot(signal_vector) gives input to each j
        self.adj_T = self.adj.T.tocsr()

        self.reset()

    def _build_erdos_renyi(self):
        """Build a directed Erdos-Renyi random graph as a sparse matrix."""
        p = self.k / (self.N - 1)
        adj = lil_matrix((self.N, self.N), dtype=np.float64)
        for i in range(self.N):
            targets = self.rng.random(self.N) < p
            targets[i] = False
            adj[i, targets] = 1.0
        return csr_matrix(adj)

    def reset(self):
        """Reset all dynamic state variables."""
        self.V = self.rng.random(self.N) * self.V_th * 0.5
        self.u = np.ones(self.N)
        self.out_degree = np.array(self.adj.sum(axis=1)).flatten()
        self.out_degree_safe = np.maximum(self.out_degree, 1)

    def propagate_avalanche(self, max_steps=500):
        """
        Propagate a single avalanche starting from currently suprathreshold neurons.

        Uses vectorized sparse matrix operations for efficiency.

        Returns
        -------
        total_fired : int
            Total number of unique neurons that fired.
        duration : int
            Number of cascade propagation rounds.
        n_initial : int
            Number of neurons in the initial (externally driven) wave.
        fired_indices : ndarray
            Indices of all neurons that fired.
        generation_sizes : list of int
            Number of neurons fired in each generation (for branching ratio).
        """
        fired_mask = self.V >= self.V_th
        initial_fired = np.where(fired_mask)[0]

        if initial_fired.size == 0:
            return 0, 0, 0, np.array([], dtype=int), []

        n_initial = initial_fired.size
        already_fired = fired_mask.copy()
        self.V[initial_fired] = 0.0

        current_fired = initial_fired
        duration = 1
        generation_sizes = [n_initial]

        for _ in range(max_steps):
            signal = np.zeros(self.N)
            signal[current_fired] = (self.alpha * self.u[current_fired]
                                     / self.out_degree_safe[current_fired])

            self.u[current_fired] -= self.u[current_fired] / self.out_degree_safe[current_fired]

            dV = self.adj_T.dot(signal)
            dV[already_fired] = 0.0
            self.V += dV

            new_fired_mask = (self.V >= self.V_th) & (~already_fired)
            new_fired = np.where(new_fired_mask)[0]

            if new_fired.size == 0:
                break

            generation_sizes.append(new_fired.size)
            already_fired[new_fired] = True
            self.V[new_fired] = 0.0
            current_fired = new_fired
            duration += 1

        fired_indices = np.where(already_fired)[0]
        return fired_indices.size, duration, n_initial, fired_indices, generation_sizes

    def get_state(self):
        """Return a copy of the current dynamic state."""
        return {
            'V': self.V.copy(),
            'u': self.u.copy(),
        }
