# Learning Neural Network Parameter Initialization Methods

This project implements a Neural Network Parameter Initialization Learning Program from scratch using NumPy to demonstrate the behavior of different initialization methods while training Neural Networks. This exercise is part of understanding how various initialization techniques (zero initialization, random initialization, and He initialization) affect neural network training performance and convergence.
The code is generated using vibe coding.
The dataset uses sklearn's make_circles for binary classification.

## ⚙️ Tech Stack
- **Languages:** Python, NumPy, Matplotlib
- **AI Tools:** Cursor AI / VibeCode
- **Integrations:** `ai-dev-tasks` for automated PRD and task generation

## Features

- **Three-Layer Neural Network**: LINEAR->RELU->LINEAR->RELU->LINEAR->SIGMOID architecture
- **Multiple Initialization Methods**: Zero, Random, and He initialization techniques
- **Comparative Analysis**: Side-by-side comparison of initialization methods
- **Convergence Detection**: Early stopping with intelligent convergence detection
- **Command-Line Interface**: Easy-to-use CLI with configurable hyperparameters
- **Comprehensive Visualization**: Cost curves and decision boundary plots
- **Educational Focus**: Demonstrates why initialization matters in neural networks
- **Real-time Display**: Plots shown on screen and saved to files

## Requirements

- Python 3.x
- NumPy >= 1.21.0
- Matplotlib >= 3.5.0
- h5py >= 3.6.0
- scikit-learn >= 1.0.0

## Installation

1. Clone or download this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

The project uses sklearn's make_circles dataset:
- **Training data**: 300 samples with noise=0.05 (seed=1)
- **Test data**: 100 samples with noise=0.05 (seed=2)
- **Features**: 2D circular data for binary classification
- **Classes**: Two concentric circles (inner and outer)

## Usage

### Basic Usage

Compare all initialization methods with default parameters:
```bash
python3 nn_init.py --all-methods
```

### Single Method Training

Train with He initialization:
```bash
python3 nn_init.py --init-method he
```

Train with Random initialization:
```bash
python3 nn_init.py --init-method random
```

Train with Zero initialization:
```bash
python3 nn_init.py --init-method zero
```

### Custom Hyperparameters

```bash
python3 nn_init.py --all-methods --learning-rate 0.005
```

### Available Command-Line Options

- `--init-method`: Specify initialization method (zero, random, he)
- `--all-methods`: Run all initialization methods sequentially for comparison
- `--learning-rate`: Set learning rate (default: 0.01)
- `--help`: Display comprehensive help documentation

## Output Files

After training, the following files are generated in the `outputs/` directory:
- `cost_comparison.png` - Training cost plot comparing all methods
- `decision_boundary_zero_init.png` - Decision boundary for zero initialization
- `decision_boundary_random_init.png` - Decision boundary for random initialization
- `decision_boundary_he_init.png` - Decision boundary for He initialization
- `training_summary.png` - Comprehensive summary plot with all visualizations

## Implementation Details

### Core Modules

- `src/neural_network.py` - Core neural network implementation with initialization methods
- `src/training.py` - Training loop and convergence detection logic
- `src/visualization.py` - Plotting functions for cost graphs and decision boundaries
- `nn_init.py` - Main program entry point with command-line interface

### Network Architecture

- **Layer 1**: 10 neurons (LINEAR -> RELU)
- **Layer 2**: 5 neurons (LINEAR -> RELU)
- **Layer 3**: 1 neuron (LINEAR -> SIGMOID)
- **Total Parameters**: Configurable based on initialization method

### Initialization Methods

- **Zero Initialization**: All weights set to 0 (demonstrates symmetry breaking problem)
- **Random Initialization**: Weights drawn from normal distribution scaled by 0.5
- **He Initialization**: Weights scaled by sqrt(2/n) for optimal RELU performance

## Educational Value

This project demonstrates:
- Impact of different initialization methods on training
- Symmetry breaking problem with zero initialization
- Importance of proper weight scaling for random initialization
- Efficiency advantages of He initialization
- Convergence detection and early stopping
- Binary classification with neural networks
- Forward and backward propagation implementation
- Cost function and gradient descent optimization

## Results Summary

Typical performance results:
- **Zero Initialization**: 50% accuracy (fails to learn - symmetry breaking)
- **Random Initialization**: 95% accuracy (learns well with proper scaling)
- **He Initialization**: 95% accuracy (learns most efficiently)

## License

Adapted from [snarktank/ai-dev-tasks](https://github.com/snarktank/ai-dev-tasks),  
licensed under the Apache License 2.0.
