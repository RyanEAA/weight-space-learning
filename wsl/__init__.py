"""wsl: weight-space learning experiments on catastrophic forgetting.

Package layout
--------------
data        datasets (Split/Permuted MNIST 7x7, MNIST-1D, optional CIFAR features)
            and the three incremental-learning scenarios of van de Ven et al. (2022)
model       a tiny MLP kept as a plain dict of numpy arrays (+ torch mirror)
metrics     accuracy matrix, ACC / BWT / FWT / forgetting, edit statistics, CIs
baselines   gradient baselines (naive, joint, EWC, SI, LwF, ER, A-GEM),
            weight-space baselines (imprinting, averaging, interpolation),
            budget-matched gradient-free search (random search, (1+1)-ES, CMA-ES)
llm         the tool API, the Anthropic / mock clients with caching and hard caps,
            and the three LLM conditions C0 / C1 / C2
runner      runs one (method, scenario, seed) configuration end to end
sweep       YAML-driven sweeps, dry-run cost estimation, tidy CSV output
plots       figures
"""
__version__ = "0.1.0"
