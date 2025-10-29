"""
Visualization Functions for Neural Network Training Results

This module provides functions for plotting cost curves and decision boundaries.
"""

import numpy as np
import matplotlib.pyplot as plt
import os


def plot_cost_curves(results, save_path=None, show_plot=True):
    """
    Plot cost curves for different initialization methods.
    
    Args:
        results (dict): Results from training multiple methods
        save_path (str): Path to save the plot (optional)
        show_plot (bool): Whether to display the plot
    """
    plt.figure(figsize=(10, 6))
    
    colors = {'zero': 'red', 'random': 'blue', 'he': 'green'}
    
    for method, result in results.items():
        costs = result['training']['costs']
        iterations = range(len(costs))
        
        plt.plot(iterations, costs, 
                color=colors.get(method, 'black'), 
                label=f'{method.capitalize()} Initialization',
                linewidth=2)
    
    plt.xlabel('Iteration')
    plt.ylabel('Cost')
    plt.title('Training Cost vs Iteration for Different Initialization Methods')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Set y-axis to log scale for better visualization
    plt.yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Cost plot saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_decision_boundary(nn, X, Y, method, save_path=None, show_plot=True):
    """
    Plot decision boundary for a trained neural network.
    
    Args:
        nn (NeuralNetwork): Trained neural network
        X (numpy.ndarray): Input data
        Y (numpy.ndarray): True labels
        method (str): Initialization method name
        save_path (str): Path to save the plot (optional)
        show_plot (bool): Whether to display the plot
    """
    # Create a mesh grid
    h = 0.01
    x_min, x_max = X[0, :].min() - 0.5, X[0, :].max() + 0.5
    y_min, y_max = X[1, :].min() - 0.5, X[1, :].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                        np.arange(y_min, y_max, h))
    
    # Make predictions on the mesh grid
    mesh_points = np.c_[xx.ravel(), yy.ravel()].T
    Z = nn.predict(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # Create the plot
    plt.figure(figsize=(8, 6))
    
    # Plot decision boundary
    plt.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=['lightcoral', 'lightblue'], alpha=0.8)
    
    # Plot data points
    scatter = plt.scatter(X[0, :], X[1, :], c=Y.ravel(), cmap=plt.cm.RdYlBu, edgecolors='black')
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(f'Decision Boundary - {method.capitalize()} Initialization')
    plt.colorbar(scatter, label='Class')
    
    # Add accuracy to the plot
    predictions = nn.predict(X)
    accuracy = np.mean(predictions == Y)
    plt.text(0.02, 0.98, f'Accuracy: {accuracy:.3f}', 
             transform=plt.gca().transAxes, 
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Decision boundary plot saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_all_decision_boundaries(results, X_test, Y_test, save_dir='outputs', show_plot=True):
    """
    Plot decision boundaries for all initialization methods.
    
    Args:
        results (dict): Results from training multiple methods
        X_test (numpy.ndarray): Test input data
        Y_test (numpy.ndarray): Test labels
        save_dir (str): Directory to save plots
        show_plot (bool): Whether to display plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    for method, result in results.items():
        nn = result['model']
        save_path = os.path.join(save_dir, f'decision_boundary_{method}_init.png')
        
        plot_decision_boundary(nn, X_test, Y_test, method, save_path, show_plot)


def create_summary_plot(results, X_test, Y_test, save_dir='outputs', show_plot=True):
    """
    Create a comprehensive summary plot with both cost curves and decision boundaries.
    
    Args:
        results (dict): Results from training multiple methods
        X_test (numpy.ndarray): Test input data
        Y_test (numpy.ndarray): Test labels
        save_dir (str): Directory to save plots
        show_plot (bool): Whether to display plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Cost curves
    ax1 = axes[0, 0]
    colors = {'zero': 'red', 'random': 'blue', 'he': 'green'}
    
    for method, result in results.items():
        costs = result['training']['costs']
        iterations = range(len(costs))
        ax1.plot(iterations, costs, 
                color=colors.get(method, 'black'), 
                label=f'{method.capitalize()} Initialization',
                linewidth=2)
    
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Cost')
    ax1.set_title('Training Cost vs Iteration')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2-4: Decision boundaries for each method
    plot_positions = [(0, 1), (1, 0), (1, 1)]
    methods = list(results.keys())
    
    for i, method in enumerate(methods):
        if i < len(plot_positions):
            ax = axes[plot_positions[i]]
            nn = results[method]['model']
            
            # Create decision boundary
            h = 0.01
            x_min, x_max = X_test[0, :].min() - 0.5, X_test[0, :].max() + 0.5
            y_min, y_max = X_test[1, :].min() - 0.5, X_test[1, :].max() + 0.5
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                np.arange(y_min, y_max, h))
            
            mesh_points = np.c_[xx.ravel(), yy.ravel()].T
            Z = nn.predict(mesh_points)
            Z = Z.reshape(xx.shape)
            
            # Plot decision boundary
            ax.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=['lightcoral', 'lightblue'], alpha=0.8)
            
            # Plot data points
            scatter = ax.scatter(X_test[0, :], X_test[1, :], c=Y_test.ravel(), 
                               cmap=plt.cm.RdYlBu, edgecolors='black')
            
            ax.set_xlabel('Feature 1')
            ax.set_ylabel('Feature 2')
            ax.set_title(f'{method.capitalize()} Initialization')
            
            # Add accuracy
            accuracy = results[method]['evaluation']['accuracy']
            ax.text(0.02, 0.98, f'Acc: {accuracy:.3f}', 
                   transform=ax.transAxes, 
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the summary plot
    save_path = os.path.join(save_dir, 'training_summary.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Summary plot saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def print_results_summary(results):
    """
    Print a formatted summary of training results.
    
    Args:
        results (dict): Results from training multiple methods
    """
    print("\n" + "="*80)
    print("TRAINING RESULTS SUMMARY")
    print("="*80)
    
    print(f"{'Method':<12} {'Final Cost':<12} {'Iterations':<12} {'Converged':<12} {'Test Acc':<12}")
    print("-"*80)
    
    for method, result in results.items():
        training = result['training']
        evaluation = result['evaluation']
        
        print(f"{method.capitalize():<12} "
              f"{training['final_cost']:<12.6f} "
              f"{training['iterations']:<12} "
              f"{str(training['converged']):<12} "
              f"{evaluation['accuracy']:<12.4f}")
    
    print("="*80)
    
    # Find best performing method
    best_method = max(results.keys(), 
                     key=lambda x: results[x]['evaluation']['accuracy'])
    best_accuracy = results[best_method]['evaluation']['accuracy']
    
    print(f"\nBest performing method: {best_method.capitalize()} "
          f"(Accuracy: {best_accuracy:.4f})")
    
    print("\nKey Observations:")
    for method, result in results.items():
        training = result['training']
        evaluation = result['evaluation']
        
        if training['converged']:
            print(f"- {method.capitalize()} initialization converged early "
                  f"(iteration {training['iterations']})")
        else:
            print(f"- {method.capitalize()} initialization did not converge "
                  f"within {training['iterations']} iterations")
    
    print("="*80)
