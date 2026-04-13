"""
Network topology generators for the neuronal avalanche simulation.

Provides functions to build directed adjacency matrices for different
network topologies: Erdos-Renyi random, Barabasi-Albert scale-free,
and Watts-Strogatz small-world.
"""

import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix


def erdos_renyi(N, k, rng=None):
    """
    Directed Erdos-Renyi random graph.

    Parameters
    ----------
    N : int
        Number of nodes.
    k : int
        Mean out-degree.
    rng : np.random.Generator, optional

    Returns
    -------
    adj : csr_matrix
        Sparse NxN adjacency matrix.
    """
    rng = rng or np.random.default_rng()
    p = k / (N - 1)
    G = nx.erdos_renyi_graph(N, p, directed=True, seed=int(rng.integers(2**31)))
    # Remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))
    return csr_matrix(nx.adjacency_matrix(G).astype(np.float64))


def barabasi_albert(N, m, rng=None):
    """
    Scale-free network via the Barabasi-Albert preferential attachment model.

    Generates an undirected BA graph, then converts edges to directed
    by randomly orienting each edge.

    Parameters
    ----------
    N : int
        Number of nodes.
    m : int
        Number of edges to attach from a new node to existing nodes.
        Mean degree will be approximately 2*m.
    rng : np.random.Generator, optional

    Returns
    -------
    adj : csr_matrix
        Sparse NxN directed adjacency matrix.
    """
    rng = rng or np.random.default_rng()
    G = nx.barabasi_albert_graph(N, m, seed=int(rng.integers(2**31)))
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes())
    for u, v in G.edges():
        if rng.random() < 0.5:
            D.add_edge(u, v)
        else:
            D.add_edge(v, u)
    return csr_matrix(nx.adjacency_matrix(D).astype(np.float64))


def watts_strogatz(N, k, p_rewire=0.1, rng=None):
    """
    Small-world network via the Watts-Strogatz model.

    Generates an undirected WS graph, then randomly orients each edge.

    Parameters
    ----------
    N : int
        Number of nodes.
    k : int
        Each node is connected to k nearest neighbors in ring topology
        (must be even).
    p_rewire : float
        Probability of rewiring each edge.
    rng : np.random.Generator, optional

    Returns
    -------
    adj : csr_matrix
        Sparse NxN directed adjacency matrix.
    """
    rng = rng or np.random.default_rng()
    k_even = k if k % 2 == 0 else k + 1
    G = nx.watts_strogatz_graph(N, k_even, p_rewire,
                                seed=int(rng.integers(2**31)))
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes())
    for u, v in G.edges():
        if rng.random() < 0.5:
            D.add_edge(u, v)
        else:
            D.add_edge(v, u)
    return csr_matrix(nx.adjacency_matrix(D).astype(np.float64))


def get_network_stats(adj):
    """
    Compute basic network statistics from a sparse adjacency matrix.

    Returns
    -------
    stats : dict
        Keys: 'N', 'num_edges', 'mean_out_degree', 'std_out_degree',
        'mean_in_degree', 'std_in_degree'.
    """
    N = adj.shape[0]
    out_deg = np.array(adj.sum(axis=1)).flatten()
    in_deg = np.array(adj.sum(axis=0)).flatten()
    return {
        'N': N,
        'num_edges': adj.nnz,
        'mean_out_degree': out_deg.mean(),
        'std_out_degree': out_deg.std(),
        'mean_in_degree': in_deg.mean(),
        'std_in_degree': in_deg.std(),
    }
