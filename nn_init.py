#!/usr/bin/env python3
"""
Neural Network Parameter Initialization Learning Program

This program demonstrates the behavior of different parameter initialization methods
while training Neural Networks. It implements a three-layer neural network and
compares zero initialization, random initialization, and He initialization methods.

Usage:
    python3 nn_init.py --init-method zero
    python3 nn_init.py --all-methods
    python3 nn_init.py --help
"""

import argparse
import sys
import os
import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from neural_network import NeuralNetwork
from training import train_model, train_multiple_methods, evaluate_model
from visualization import plot_cost_curves, plot_all_decision_boundaries, create_summary_plot, print_results_summary


def load_dataset():
    """
    Load and prepare the make_circles dataset.
    
    Returns:
        tuple: (X_train, Y_train, X_test, Y_test)
    """
    # Generate make_circles dataset
    X, Y = make_circles(n_samples=500, noise=0.1, random_state=42)
    
    # Reshape Y to be (1, m) for neural network compatibility
    Y = Y.reshape(1, -1)
    
    # Split into train and test sets (400 train, 100 test)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X.T, Y.T, test_size=100, random_state=42, stratify=Y.T
    )
    
    # Transpose back to (n_features, m_samples) format
    X_train = X_train.T
    X_test = X_test.T
    Y_train = Y_train.T
    Y_test = Y_test.T
    
    print(f"Dataset loaded:")
    print(f"  Training set: {X_train.shape[1]} samples")
    print(f"  Test set: {X_test.shape[1]} samples")
    print(f"  Features: {X_train.shape[0]}")
    
    return X_train, Y_train, X_test, Y_test


def run_single_method(init_method, learning_rate, num_iterations):
    """
    Run training with a single initialization method.
    
    Args:
        init_method (str): Initialization method to use
        learning_rate (float): Learning rate for training
        num_iterations (int): Maximum number of iterations
    """
    print(f"\n{'='*60}")
    print(f"Training with {init_method.upper()} initialization")
    print(f"{'='*60}")
    
    # Load dataset
    X_train, Y_train, X_test, Y_test = load_dataset()
    
    # Create and train model
    nn = NeuralNetwork(init_method=init_method)
    training_results = train_model(nn, X_train, Y_train, learning_rate, num_iterations)
    
    # Evaluate model
    evaluation_results = evaluate_model(nn, X_test, Y_test)
    
    # Print results
    print(f"\nResults:")
    print(f"  Final Cost: {training_results['final_cost']:.6f}")
    print(f"  Iterations: {training_results['iterations']}")
    print(f"  Converged: {training_results['converged']}")
    print(f"  Test Accuracy: {evaluation_results['accuracy']:.4f}")
    
    # Create visualizations
    os.makedirs('outputs', exist_ok=True)
    
    # Plot decision boundary
    from visualization import plot_decision_boundary
    plot_decision_boundary(nn, X_test, Y_test, init_method, 
                          f'outputs/decision_boundary_{init_method}_init.png', 
                          show_plot=False)
    
    print(f"\nVisualization saved to outputs/decision_boundary_{init_method}_init.png")


def run_all_methods(learning_rate, num_iterations):
    """
    Run training with all initialization methods for comparison.
    
    Args:
        learning_rate (float): Learning rate for training
        num_iterations (int): Maximum number of iterations
    """
    print(f"\n{'='*60}")
    print("Training with ALL initialization methods for comparison")
    print(f"{'='*60}")
    
    # Load dataset
    X_train, Y_train, X_test, Y_test = load_dataset()
    
    # Train all methods
    methods = ['zero', 'random', 'he']
    results = train_multiple_methods(X_train, Y_train, X_test, Y_test, 
                                   learning_rate, num_iterations, methods)
    
    # Print summary
    print_results_summary(results)
    
    # Create visualizations
    os.makedirs('outputs', exist_ok=True)
    
    # Plot cost curves
    plot_cost_curves(results, 'outputs/cost_comparison.png', show_plot=False)
    
    # Plot decision boundaries
    plot_all_decision_boundaries(results, X_test, Y_test, 'outputs', show_plot=False)
    
    # Create summary plot
    create_summary_plot(results, X_test, Y_test, 'outputs', show_plot=False)
    
    print(f"\nAll visualizations saved to outputs/ directory")


def validate_init_method(method):
    """
    Validate initialization method.
    
    Args:
        method (str): Initialization method to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    valid_methods = ['zero', 'random', 'he']
    return method.lower() in valid_methods


def print_help():
    """
    Print comprehensive help information.
    """
    help_text = """
Neural Network Parameter Initialization Learning Program

DESCRIPTION:
    This program demonstrates the behavior of different parameter initialization 
    methods while training Neural Networks. It implements a three-layer neural 
    network and compares zero initialization, random initialization, and He 
    initialization methods.

NETWORK ARCHITECTURE:
    Three-layer neural network: LINEAR->RELU->LINEAR->RELU->LINEAR->SIGMOID
    - Layer 1: 10 neurons (LINEAR -> RELU)
    - Layer 2: 5 neurons (LINEAR -> RELU)  
    - Layer 3: 1 neuron (LINEAR -> SIGMOID)

DATASET:
    Uses sklearn make_circles dataset with 400 training samples and 100 test samples.

INITIALIZATION METHODS:
    zero    - All weights initialized to 0
    random  - Weights drawn from standard normal distribution
    he      - He initialization: weights scaled by sqrt(2/n)

USAGE:
    python3 nn_init.py --init-method METHOD [--learning-rate RATE]
    python3 nn_init.py --all-methods [--learning-rate RATE]
    python3 nn_init.py --help

OPTIONS:
    --init-method METHOD    Specify initialization method (zero, random, he)
    --all-methods          Run all initialization methods for comparison
    --learning-rate RATE   Set learning rate (default: 0.01)
    --help                 Show this help message

EXAMPLES:
    # Train with He initialization
    python3 nn_init.py --init-method he
    
    # Train with custom learning rate
    python3 nn_init.py --init-method random --learning-rate 0.005
    
    # Compare all methods
    python3 nn_init.py --all-methods
    
    # Compare all methods with custom learning rate
    python3 nn_init.py --all-methods --learning-rate 0.02

OUTPUT:
    The program generates:
    - Cost vs iteration plots
    - Decision boundary visualizations
    - Training progress output
    - Final results summary

FILES CREATED:
    - outputs/cost_comparison.png (when using --all-methods)
    - outputs/decision_boundary_[method]_init.png
    - outputs/training_summary.png (when using --all-methods)

TRAINING DETAILS:
    - Maximum iterations: 15,000
    - Early stopping: Enabled with convergence detection
    - Cost monitoring: Every 1,000 iterations
    - Loss function: Binary cross-entropy
    - Optimizer: Gradient descent
"""
    print(help_text)


def main():
    """
    Main function to handle command-line arguments and execute training.
    """
    parser = argparse.ArgumentParser(
        description='Neural Network Parameter Initialization Learning Program',
        add_help=False  # We'll handle help manually
    )
    
    # Add arguments
    parser.add_argument('--init-method', 
                       choices=['zero', 'random', 'he'],
                       help='Specify initialization method')
    parser.add_argument('--all-methods', 
                       action='store_true',
                       help='Run all initialization methods for comparison')
    parser.add_argument('--learning-rate', 
                       type=float, 
                       default=0.01,
                       help='Learning rate for training (default: 0.01)')
    parser.add_argument('--help', 
                       action='store_true',
                       help='Show help message')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Handle help
    if args.help:
        print_help()
        return
    
    # Validate arguments
    if not args.init_method and not args.all_methods:
        print("Error: Must specify either --init-method or --all-methods")
        print("Use --help for usage information")
        sys.exit(1)
    
    if args.init_method and args.all_methods:
        print("Error: Cannot specify both --init-method and --all-methods")
        print("Use --help for usage information")
        sys.exit(1)
    
    # Validate learning rate
    if args.learning_rate <= 0:
        print("Error: Learning rate must be positive")
        sys.exit(1)
    
    # Set training parameters
    learning_rate = args.learning_rate
    num_iterations = 15000
    
    print("Neural Network Parameter Initialization Learning Program")
    print("="*60)
    print(f"Learning rate: {learning_rate}")
    print(f"Max iterations: {num_iterations}")
    
    try:
        if args.all_methods:
            run_all_methods(learning_rate, num_iterations)
        else:
            run_single_method(args.init_method, learning_rate, num_iterations)
            
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
