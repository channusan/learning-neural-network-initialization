# Neural Network Parameter Initialization Learning Program

## Overview

This program demonstrates the behavior of different parameter initialization methods while training Neural Networks. It implements a three-layer neural network and compares zero initialization, random initialization, and He initialization methods.

## Features

- Three-layer neural network: LINEAR->RELU->LINEAR->RELU->LINEAR->SIGMOID
- Three initialization methods: zero, random, and He initialization
- Training on sklearn make_circles dataset (300 train, 100 test samples)
- Cost monitoring every 1000 iterations
- Early stopping with convergence detection
- Visualization of cost curves and decision boundaries
- Command-line interface with flexible options

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run with a specific initialization method:
```bash
python3 nn_init.py --init-method zero
python3 nn_init.py --init-method random
python3 nn_init.py --init-method he
```

Run all initialization methods for comparison:
```bash
python3 nn_init.py --all-methods
```

### Options

- `--init-method {zero,random,he}`: Specify a single initialization method
- `--all-methods`: Run all initialization methods sequentially
- `--learning-rate FLOAT`: Set learning rate (default: 0.01)
- `--help`: Show help message and usage instructions

### Examples

```bash
# Run with He initialization and custom learning rate
python3 nn_init.py --init-method he --learning-rate 0.005

# Compare all methods
python3 nn_init.py --all-methods

# Get help
python3 nn_init.py --help
```

## Output

The program generates:
- Cost vs iteration plots (displayed on screen and saved to `outputs/cost_comparison.png`)
- Decision boundary plots (displayed on screen and saved to `outputs/decision_boundary_[method].png`)
- Console output with cost every 1000 iterations
- Final results summary with accuracies and convergence information

## Network Architecture

- Layer 1: 10 neurons (LINEAR -> RELU)
- Layer 2: 5 neurons (LINEAR -> RELU)  
- Layer 3: 1 neuron (LINEAR -> SIGMOID)

## Dependencies

- numpy: Numerical computations
- matplotlib: Plotting and visualization
- h5py: Data handling
- scikit-learn: Dataset generation
