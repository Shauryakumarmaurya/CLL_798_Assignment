# Neuronal Avalanches and Self-Organized Criticality in the Brain

A complexity science project studying self-organized criticality (SOC) in neuronal networks. The simulation implements an integrate-and-fire neural network with short-term synaptic depression (Levina, Herrmann & Geisel, 2007), which naturally self-organizes to a critical state producing power-law distributed neuronal avalanches.

## Project Structure

```
├── src/
│   ├── model.py           # Core neural network model
│   ├── simulation.py      # Simulation runner with avalanche detection
│   ├── analysis.py        # Power-law fitting and statistical analysis
│   ├── visualization.py   # Plotting functions
│   └── connectivity.py    # Network topology generators
├── notebooks/
│   └── main_analysis.ipynb  # Reproducible analysis notebook
├── report/
│   ├── main.tex           # LaTeX manuscript
│   ├── references.bib     # Bibliography
│   └── figures/           # Generated figures
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Running the Simulation

Run the full analysis pipeline via the Jupyter notebook:

```bash
jupyter notebook notebooks/main_analysis.ipynb
```

Or run simulations directly:

```python
from src.model import NeuronalNetwork
from src.simulation import run_simulation

network = NeuronalNetwork(N=1000, k=10, alpha=1.5, tau_r=500, h=0.005)
results = run_simulation(network, total_steps=500000, warmup_steps=50000)
```

## Model Description

The model consists of N integrate-and-fire neurons connected on a directed random graph. Key features:

- **External drive (noise)**: Each neuron receives independent Poisson input at rate h
- **Synaptic depression**: After a presynaptic neuron fires, the synapse's efficacy decreases and slowly recovers with time constant tau_r
- **Self-organized criticality**: The depression/recovery dynamics self-tune the effective branching ratio toward 1 (the critical point)

## References

- Bak, P., Tang, C., & Wiesenfeld, K. (1987). Self-organized criticality: An explanation of the 1/f noise. *Physical Review Letters*, 59(4), 381.
- Beggs, J. M., & Plenz, D. (2003). Neuronal avalanches in neocortical circuits. *Journal of Neuroscience*, 23(35), 11167-11177.
- Levina, A., Herrmann, J. M., & Geisel, T. (2007). Dynamical synapses causing self-organized criticality in neural networks. *Nature Physics*, 3(12), 857-860.
- Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). Power-law distributions in empirical data. *SIAM Review*, 51(4), 661-703.

## Acknowledgments

This project was completed with the assistance of Cursor IDE (Claude AI) for code generation, analysis, and report writing.
