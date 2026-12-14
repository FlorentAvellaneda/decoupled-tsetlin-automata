# Reproducing Figure 1: Decoupled Tsetlin Automata

## Requirements

* `numpy`
* `matplotlib`

## Installation

Create the virtual environment:

```bash
python3 -m venv monenv
source monenv/bin/activate
pip install -r requirements.txt
```

## Usage

Quick execution test (**not** scientifically calibrated — 8 trials, `N=10`, capped
horizon; it verifies that the code runs, not that the curves are correct):

```bash
python reproduce_four_experiments.py --mode diagnostic
```

Paper settings (default: 100 trials, `N=100`, 17 grid points per curve, uncapped
horizon). This is the run that reproduces Figure 1, and it is long:

```bash
python reproduce_four_experiments.py --mode paper
```

