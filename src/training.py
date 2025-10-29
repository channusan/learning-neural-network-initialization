"""
Training Loop Implementation with Convergence Detection

This module handles the training process including cost calculation,
convergence detection, and early stopping.
"""

import numpy as np
from neural_network import NeuralNetwork


def compute_cost(AL, Y):
    """
    Compute binary cross-entropy cost.
    
    Args:
        AL (numpy.ndarray): Predictions from forward propagation
        Y (numpy.ndarray): True labels
        
    Returns:
        float: Binary cross-entropy cost
    """
    m = Y.shape[1]
    
    # Add small epsilon to prevent log(0)
    epsilon = 1e-15
    AL_clipped = np.clip(AL, epsilon, 1 - epsilon)
    
    # Compute binary cross-entropy cost
    cost = -(1/m) * np.sum(Y * np.log(AL_clipped) + (1 - Y) * np.log(1 - AL_clipped))
    
    return float(np.squeeze(cost))


def check_convergence(costs, window_size=100, tolerance=1e-4):
    """
    Check if the model has converged based on recent cost values.
    
    Args:
        costs (list): List of cost values
        window_size (int): Number of recent iterations to consider
        tolerance (float): Minimum change threshold for convergence
        
    Returns:
        bool: True if converged, False otherwise
    """
    if len(costs) < window_size:
        return False
    
    # Get recent costs
    recent_costs = costs[-window_size:]
    
    # Check if the improvement in the last half of the window is minimal
    mid_point = len(recent_costs) // 2
    first_half = recent_costs[:mid_point]
    second_half = recent_costs[mid_point:]
    
    # Calculate average improvement
    avg_first = np.mean(first_half)
    avg_second = np.mean(second_half)
    
    # Check if the relative improvement is below tolerance
    if avg_first == 0:
        return False
    
    relative_improvement = abs(avg_first - avg_second) / avg_first
    
    return relative_improvement < tolerance


def train_model(nn, X_train, Y_train, learning_rate=0.01, num_iterations=15000, 
                print_cost=True, convergence_window=500, convergence_tolerance=1e-4):
    """
    Train the neural network model.
    
    Args:
        nn (NeuralNetwork): Neural network instance
        X_train (numpy.ndarray): Training input data
        Y_train (numpy.ndarray): Training labels
        learning_rate (float): Learning rate for gradient descent
        num_iterations (int): Maximum number of training iterations
        print_cost (bool): Whether to print cost every 1000 iterations
        convergence_window (int): Window size for convergence detection
        convergence_tolerance (float): Tolerance for convergence detection
        
    Returns:
        dict: Training results including costs, iterations, and convergence info
    """
    costs = []
    converged = False
    final_iteration = num_iterations
    
    print(f"Training with {nn.init_method} initialization...")
    print(f"Learning rate: {learning_rate}")
    print(f"Max iterations: {num_iterations}")
    print("-" * 50)
    
    for i in range(num_iterations):
        # Forward propagation
        AL, caches = nn.forward_propagation(X_train)
        
        # Compute cost
        cost = compute_cost(AL, Y_train)
        costs.append(cost)
        
        # Backward propagation
        grads = nn.backward_propagation(AL, Y_train, caches)
        
        # Update parameters
        nn.update_parameters(grads, learning_rate)
        
        # Print cost every 1000 iterations
        if print_cost and i % 1000 == 0:
            print(f"Iteration {i:5d}: Cost = {cost:.6f}")
        
        # Check for convergence (disabled for now to allow full training)
        # if i >= convergence_window:
        #     if check_convergence(costs, convergence_window, convergence_tolerance):
        #         converged = True
        #         final_iteration = i + 1
        #         print(f"\nConverged at iteration {final_iteration}")
        #         break
    
    # Print final cost
    if not converged:
        print(f"Iteration {final_iteration:5d}: Cost = {costs[-1]:.6f}")
    
    print(f"\nTraining completed!")
    print(f"Final cost: {costs[-1]:.6f}")
    print(f"Total iterations: {final_iteration}")
    print(f"Converged: {converged}")
    
    return {
        'costs': costs,
        'final_cost': costs[-1],
        'iterations': final_iteration,
        'converged': converged,
        'init_method': nn.init_method,
        'learning_rate': learning_rate
    }


def evaluate_model(nn, X_test, Y_test):
    """
    Evaluate the trained model on test data.
    
    Args:
        nn (NeuralNetwork): Trained neural network
        X_test (numpy.ndarray): Test input data
        Y_test (numpy.ndarray): Test labels
        
    Returns:
        dict: Evaluation results including accuracy and predictions
    """
    # Make predictions
    predictions = nn.predict(X_test)
    
    # Calculate accuracy
    accuracy = np.mean(predictions == Y_test)
    
    return {
        'accuracy': accuracy,
        'predictions': predictions,
        'true_labels': Y_test
    }


def train_multiple_methods(X_train, Y_train, X_test, Y_test, learning_rate=0.01, 
                          num_iterations=15000, methods=['zero', 'random', 'he']):
    """
    Train models with different initialization methods for comparison.
    
    Args:
        X_train (numpy.ndarray): Training input data
        Y_train (numpy.ndarray): Training labels
        X_test (numpy.ndarray): Test input data
        Y_test (numpy.ndarray): Test labels
        learning_rate (float): Learning rate for gradient descent
        num_iterations (int): Maximum number of training iterations
        methods (list): List of initialization methods to try
        
    Returns:
        dict: Results for each initialization method
    """
    results = {}
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Training with {method.upper()} initialization")
        print(f"{'='*60}")
        
        # Create and train model
        nn = NeuralNetwork(init_method=method)
        training_results = train_model(nn, X_train, Y_train, learning_rate, num_iterations)
        
        # Evaluate model
        evaluation_results = evaluate_model(nn, X_test, Y_test)
        
        # Combine results
        results[method] = {
            'training': training_results,
            'evaluation': evaluation_results,
            'model': nn
        }
        
        print(f"Test Accuracy: {evaluation_results['accuracy']:.4f}")
    
    return results
