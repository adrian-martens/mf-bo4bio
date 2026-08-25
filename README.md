# Supplementary Code: Multi-Fidelity Batch Bayesian Optimization and Bioprocess Simulation

This repository contains the supplementary code accompanying the paper:

📄 **“Bioprocess Development Across Scales Using Multi-Fidelity Batch Bayesian Optimization”**  
*Authors: Adrian Martens, Mathias Neufang, Alessandro Butté, Moritz von Stosch, Antonio del Rio Chanona, Laura Marie Helleckes*  
[arXiv:2508.10970](https://arxiv.org/abs/2508.10970)  

---

## Overview

This repository provides the implementation of the methods and experiments described in the paper.
It is intended to help readers reproduce key results, explore the methodology, and extend it for related research.

The code is written in **Python 3.11** and includes:

* Bioprocess simulation model
* Proposed BO workflow
* Parallelized optimization test runs
* Experimental results
* Visualization utilities for reproducing the figures in the paper

---

## Repository Structure

```
.
├── explanation.md                      # Detailed description of each module in src/mfbo4bio
├── notebooks/                          # Jupyter notebooks for visualization and demonstration
│   ├── cell_parameters.py              # Shared cell/clone parameter definitions used by notebooks
│   ├── cho_model_showcase.ipynb        # Simulation showcase of CHO model
│   ├── clone_distribution_plot.ipynb   # Visualize clone parameter distributions
│   ├── graphs.ipynb                    # Script to generate figures for the paper
│   └── performance_plots.ipynb         # Analyze results and create performance plots
├── results_fixed-feeding-MTP/          # Results: fixed-feeding MTP scenario
├── results_flexible-feeding-MTP/       # Results: flexible-feeding MTP scenario
├── results_no-feeding-MTP/             # Results: no-feeding MTP scenario
├── run/                                # Scripts to run experiments in parallel
│   ├── run_all_bo_scenarios.py         # Run all BO test scenarios in parallel
│   ├── run_industrial_scenarios.py     # Run industrial scenario experiments
│   └── run_single_bo_scenario.py       # Helper script to run a single BO scenario
├── src/mfbo4bio/                       # Core implementation of MF-BO framework
│   ├── bo_core/                        # Core BO loop
│   │   ├── acquisition.py              # Acquisition function construction
│   │   ├── candidate_generation.py     # Candidate proposal and optimization
│   │   ├── engine.py                   # Main BO iteration loop
│   │   ├── fidelity_selection.py       # Cross-fidelity scoring
│   │   └── state.py                    # Mutable run state tracking
│   ├── clone_creator.py                # Create varied clone parameter sets
│   ├── conditions_data.py              # Store and manage clone parameters
│   ├── config.py                       # Typed configuration dataclasses
│   ├── mfbo_GIBBON.py                  # MF-BO with GIBBON acquisition function
│   ├── mfbo_qLogEI.py                  # MF-BO with qLogEI acquisition function
│   ├── mfbo_qUCB.py                    # MF-BO with qUCB acquisition function
│   ├── optimization.py                 # Custom grid search optimization routines
│   ├── pipeline.py                     # Top-level BO and industrial runners
│   ├── presets.py                      # Frozen preset configurations for batch runs
│   ├── randomness.py                   # Deterministic seed management
│   ├── results.py                      # Output path management and JSON serialization
│   ├── utils.py                        # General helper functions
│   ├── validation.py                   # Input data guards
│   └── virtual_lab.py                  # Bioprocess simulation code
├── tests/                              # Unit and regression tests
├── .gitignore                          # Git ignore rules
├── .pre-commit-config.yaml             # Pre-commit hook configuration
├── LICENSE                             # MIT license
├── pyproject.toml                      # Project/package configuration
├── README.md                           # Project description and instructions
├── requirements.txt                    # Python dependencies
└── uv.lock                             # Lock file for uv package manager

```

---

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

1. Clone the repository:

   ```bash
   git clone https://github.com/adrian-martens/mf-bo4bio.git
   cd mf-bo4bio
   ```

2. Install dependencies and the `mfbo4bio` package (editable) into a `.venv`:

   ```bash
   uv sync
   ```

   Alternatively, using `pip`:

   ```bash
   python -m venv .venv
   source .venv/bin/activate    # On Linux/Mac
   .venv\Scripts\activate       # On Windows
   pip install -e .
   ```

   Or, using `conda`:

   ```bash
   conda create -n mfbo4bio python=3.11
   conda activate mfbo4bio
   pip install -r requirements.txt
   pip install -e .
   ```

---

## Usage

### 1. Running Experiments

To reproduce the experiments from the paper, use the scripts in the `run/` directory.  
All runs are executed in parallel.  

Run **all Bayesian Optimization (BO) scenarios**:

```bash
uv run python run/run_all_bo_scenarios.py      # for the BO workflow
uv run python run/run_industrial_scenarios.py  # for the industrial comparison scenario
```

### 2. Reproducing Figures

Notebooks for visualization and figure creation are provided in `notebooks/`.
For example, to recreate the figures from the paper:

```bash
uv run jupyter lab notebooks/graphs.ipynb
```

Other useful notebooks:
* `cho_model_showcase.ipynb` – showcase of the CHO model simulation
* `clone_distribution_plot.ipynb` – visualize clone parameter distributions
* `performance_plots.ipynb` – performance analysis and plotting

---

## Citation

If you use this code, please cite our paper:

```bibtex
@misc{martens2025bioprocessdevelopmentscales, 
  title         = {Bioprocess Development Across Scales Using Multi-Fidelity Batch Bayesian Optimization}, 
  author        = {Adrian Martens and Mathias Neufang and Alessandro Butté and Moritz von Stosch and Antonio del Rio Chanona and Laura Marie Helleckes}, 
  year          = {2025}, 
  eprint        = {2508.10970}, 
  primaryClass  = {q-bio.QM}, 
  url           = {https://arxiv.org/abs/2508.10970}, 
  }
```

---

## License

This code is released under the **MIT License** (see `LICENSE` file).
