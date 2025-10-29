"""
Neural Network Implementation with Different Initialization Methods

This module implements a three-layer neural network with support for
zero, random, and He initialization methods.
"""

import numpy as np


class NeuralNetwork:
    """
    Three-layer neural network: LINEAR->RELU->LINEAR->RELU->LINEAR->SIGMOID
    
    Architecture:
    - Layer 1: 10 neurons (LINEAR -> RELU)
    - Layer 2: 5 neurons (LINEAR -> RELU)
    - Layer 3: 1 neuron (LINEAR -> SIGMOID)
    """
    
    def __init__(self, layer_sizes=(2, 10, 5, 1), init_method='he', random_seed=42):
        """
        Initialize the neural network.
        
        Args:
            layer_sizes (tuple): Size of each layer (input, hidden1, hidden2, output)
            init_method (str): Initialization method ('zero', 'random', 'he')
            random_seed (int): Random seed for reproducibility
        """
        self.layer_sizes = layer_sizes
        self.init_method = init_method
        self.random_seed = random_seed
        
        # Set random seed for reproducibility
        np.random.seed(random_seed)
        
        # Initialize parameters
        self.parameters = self._initialize_parameters()
        
    def _initialize_parameters(self):
        """
        Initialize network parameters based on the specified method.
        
        Returns:
            dict: Dictionary containing W1, b1, W2, b2, W3, b3
        """
        parameters = {}
        L = len(self.layer_sizes)  # Number of layers
        
        for l in range(1, L):
            if self.init_method == 'zero':
                parameters['W' + str(l)] = np.zeros((self.layer_sizes[l], self.layer_sizes[l-1]))
                parameters['b' + str(l)] = np.zeros((self.layer_sizes[l], 1))
                
            elif self.init_method == 'random':
                parameters['W' + str(l)] = np.random.randn(self.layer_sizes[l], self.layer_sizes[l-1]) * 0.01
                parameters['b' + str(l)] = np.zeros((self.layer_sizes[l], 1))
                
            elif self.init_method == 'he':
                # He initialization: sqrt(2/n) where n is the number of inputs
                parameters['W' + str(l)] = np.random.randn(self.layer_sizes[l], self.layer_sizes[l-1]) * np.sqrt(2.0 / self.layer_sizes[l-1])
                parameters['b' + str(l)] = np.zeros((self.layer_sizes[l], 1))
                
            else:
                raise ValueError(f"Unknown initialization method: {self.init_method}")
                
        return parameters
    
    def _sigmoid(self, Z):
        """
        Sigmoid activation function with numerical stability.
        
        Args:
            Z (numpy.ndarray): Input to sigmoid function
            
        Returns:
            numpy.ndarray: Sigmoid output
        """
        # Clip Z to prevent overflow
        Z_clipped = np.clip(Z, -500, 500)
        return 1 / (1 + np.exp(-Z_clipped))
    
    def _relu(self, Z):
        """
        ReLU activation function.
        
        Args:
            Z (numpy.ndarray): Input to ReLU function
            
        Returns:
            numpy.ndarray: ReLU output
        """
        return np.maximum(0, Z)
    
    def _sigmoid_derivative(self, A):
        """
        Derivative of sigmoid function.
        
        Args:
            A (numpy.ndarray): Sigmoid output
            
        Returns:
            numpy.ndarray: Sigmoid derivative
        """
        return A * (1 - A)
    
    def _relu_derivative(self, Z):
        """
        Derivative of ReLU function.
        
        Args:
            Z (numpy.ndarray): Input to ReLU function
            
        Returns:
            numpy.ndarray: ReLU derivative
        """
        return (Z > 0).astype(float)
    
    def forward_propagation(self, X):
        """
        Forward propagation through the network.
        
        Args:
            X (numpy.ndarray): Input data (n_features, m_samples)
            
        Returns:
            tuple: (AL, caches) where AL is the final output and caches contains intermediate values
        """
        caches = []
        A = X
        
        # Layer 1: LINEAR -> RELU
        Z1 = np.dot(self.parameters['W1'], A) + self.parameters['b1']
        A1 = self._relu(Z1)
        caches.append({'Z': Z1, 'A': A})
        
        # Layer 2: LINEAR -> RELU
        Z2 = np.dot(self.parameters['W2'], A1) + self.parameters['b2']
        A2 = self._relu(Z2)
        caches.append({'Z': Z2, 'A': A1})
        
        # Layer 3: LINEAR -> SIGMOID
        Z3 = np.dot(self.parameters['W3'], A2) + self.parameters['b3']
        A3 = self._sigmoid(Z3)
        caches.append({'Z': Z3, 'A': A2})
        
        return A3, caches
    
    def backward_propagation(self, AL, Y, caches):
        """
        Backward propagation to compute gradients.
        
        Args:
            AL (numpy.ndarray): Final output from forward propagation
            Y (numpy.ndarray): True labels
            caches (list): Caches from forward propagation
            
        Returns:
            dict: Gradients for each parameter
        """
        m = Y.shape[1]
        grads = {}
        
        # Output layer gradient (sigmoid)
        dAL = -(np.divide(Y, AL) - np.divide(1 - Y, 1 - AL))
        
        # Layer 3: SIGMOID -> LINEAR
        A2 = caches[2]['A']
        Z3 = caches[2]['Z']
        dZ3 = dAL * self._sigmoid_derivative(AL)
        grads['dW3'] = (1/m) * np.dot(dZ3, A2.T)
        grads['db3'] = (1/m) * np.sum(dZ3, axis=1, keepdims=True)
        dA2 = np.dot(self.parameters['W3'].T, dZ3)
        
        # Layer 2: RELU -> LINEAR
        A1 = caches[1]['A']
        Z2 = caches[1]['Z']
        dZ2 = dA2 * self._relu_derivative(Z2)
        grads['dW2'] = (1/m) * np.dot(dZ2, A1.T)
        grads['db2'] = (1/m) * np.sum(dZ2, axis=1, keepdims=True)
        dA1 = np.dot(self.parameters['W2'].T, dZ2)
        
        # Layer 1: RELU -> LINEAR
        A0 = caches[0]['A']
        Z1 = caches[0]['Z']
        dZ1 = dA1 * self._relu_derivative(Z1)
        grads['dW1'] = (1/m) * np.dot(dZ1, A0.T)
        grads['db1'] = (1/m) * np.sum(dZ1, axis=1, keepdims=True)
        
        return grads
    
    def update_parameters(self, grads, learning_rate):
        """
        Update parameters using gradient descent.
        
        Args:
            grads (dict): Gradients computed from backward propagation
            learning_rate (float): Learning rate for parameter updates
        """
        L = len(self.parameters) // 2
        
        for l in range(1, L + 1):
            self.parameters['W' + str(l)] -= learning_rate * grads['dW' + str(l)]
            self.parameters['b' + str(l)] -= learning_rate * grads['db' + str(l)]
    
    def predict(self, X):
        """
        Make predictions on input data.
        
        Args:
            X (numpy.ndarray): Input data
            
        Returns:
            numpy.ndarray: Predictions (0 or 1)
        """
        AL, _ = self.forward_propagation(X)
        predictions = (AL > 0.5).astype(int)
        return predictions
    
    def get_parameters(self):
        """
        Get current network parameters.
        
        Returns:
            dict: Current parameters
        """
        return self.parameters.copy()
