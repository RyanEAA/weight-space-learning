#!/usr/bin/env python
"""Make every figure from one or more runs.csv files.

    .venv/bin/python scripts/make_figures.py results/baselines_split_mnist/runs.csv figures/baselines
    .venv/bin/python scripts/make_figures.py results/baselines_split_mnist/runs.csv results/llm_pilot/runs.csv figures/pilot
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsl.plots import main  # noqa: E402

if __name__ == "__main__":
    main()
