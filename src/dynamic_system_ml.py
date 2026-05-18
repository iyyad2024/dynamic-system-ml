"""
Dynamic System Identification using Machine Learning

This module implements a complete pipeline for identifying parameters of a 
first-order discrete-time linear system using supervised machine learning.

The system is modeled as:
    y(k) = a*y(k-1) + b*u(k) + w(k)

Where:
    - y(k): output at time step k
    - u(k): binary input signal
    - a: feedback/damping coefficient
    - b: input gain coefficient
    - w(k): measurement noise

Author: Dynamic Systems Lab
Date: 2026
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from pathlib import Path


class DynamicSystemIdentifier:
    """
    Identifies parameters of a first-order discrete-time linear system
    using machine learning (Linear Regression).
    
    Attributes:
        true_a (float): True system damping coefficient
        true_b (float): True system gain coefficient
        noise_std (float): Standard deviation of measurement noise
        seed (int): Random seed for reproducibility
        model (LinearRegression): Trained regression model
        metrics (dict): Performance metrics after training
    """
    
    def __init__(self, true_a=0.8, true_b=0.6, noise_std=0.05, seed=42):
        """
        Initialize the Dynamic System Identifier.
        
        Parameters:
            true_a (float): True system damping coefficient, typically in [0, 1)
            true_b (float): True system gain coefficient
            noise_std (float): Gaussian measurement noise standard deviation
            seed (int): Random seed for reproducibility
        """
        self.true_a = true_a
        self.true_b = true_b
        self.noise_std = noise_std
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        
        # Data storage
        self.u = None  # Input signal
        self.y = None  # Output signal
        self.X = None  # Feature matrix
        self.Y = None  # Target vector
        
        # Training/test split
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred_train = None
        self.y_pred_test = None
        
        # Model and metrics
        self.model = None
        self.metrics = {}
    
    def generate_binary_input(self, n_samples, switch_prob=0.3):
        """
        Generate a binary random input signal.
        
        Parameters:
            n_samples (int): Number of time steps to generate
            switch_prob (float): Probability of switching state at each step
        
        Returns:
            np.ndarray: Binary input signal u(t) with shape (n_samples,)
        """
        # Initialize with random binary value
        u = np.zeros(n_samples)
        u[0] = self.rng.binomial(1, 0.5)
        
        # Generate signal with switching probability
        for k in range(1, n_samples):
            # Switch state with probability switch_prob, otherwise maintain
            if self.rng.rand() < switch_prob:
                u[k] = 1 - u[k-1]
            else:
                u[k] = u[k-1]
        
        return u
    
    def simulate_system(self, u):
        """
        Simulate the first-order discrete-time linear system.
        
        System dynamics:
            y(k) = a*y(k-1) + b*u(k) + w(k)
        
        Parameters:
            u (np.ndarray): Input signal with shape (n_samples,)
        
        Returns:
            np.ndarray: Output signal y(t) with shape (n_samples,)
        """
        n_samples = len(u)
        y = np.zeros(n_samples)
        
        # Initial condition (typically zero)
        y[0] = 0.0
        
        # Simulate system dynamics
        for k in range(1, n_samples):
            # Deterministic dynamics
            y_deterministic = self.true_a * y[k-1] + self.true_b * u[k]
            
            # Add Gaussian measurement noise
            noise = self.rng.normal(0, self.noise_std)
            
            y[k] = y_deterministic + noise
        
        return y
    
    def build_feature_matrix(self, u, y, lag=1):
        """
        Build feature matrix for regression from input-output data.
        
        Features: [u(t), y(t-1)]
        Target: y(t)
        
        This creates an ARX(1,1) model structure:
            y(t) = a*y(t-1) + b*u(t)
        
        Parameters:
            u (np.ndarray): Input signal
            y (np.ndarray): Output signal
            lag (int): Number of lagged output terms to include
        
        Returns:
            tuple: (X, Y) where
                X (np.ndarray): Feature matrix with shape (n_samples - lag, lag + 1)
                Y (np.ndarray): Target vector with shape (n_samples - lag,)
        """
        n_samples = len(u)
        n_features = lag + 1  # lagged outputs + current input
        
        # Initialize matrices
        X = np.zeros((n_samples - lag, n_features))
        Y = np.zeros(n_samples - lag)
        
        # Build features for each time step
        for k in range(lag, n_samples):
            # Current input u(k)
            X[k - lag, 0] = u[k]
            
            # Lagged outputs y(k-1), y(k-2), ...
            for i in range(lag):
                X[k - lag, 1 + i] = y[k - 1 - i]
            
            # Target: y(k)
            Y[k - lag] = y[k]
        
        return X, Y
    
    def generate_data(self, n_samples=500):
        """
        Generate complete dataset: input signal and system output.
        
        Parameters:
            n_samples (int): Number of time steps to generate
        
        Returns:
            tuple: (u, y) input and output signals
        """
        # Generate binary input
        self.u = self.generate_binary_input(n_samples, switch_prob=0.3)
        
        # Simulate system
        self.y = self.simulate_system(self.u)
        
        return self.u, self.y
    
    def train(self, test_size=0.3):
        """
        Train the Linear Regression model to identify system parameters.
        
        Parameters:
            test_size (float): Fraction of data to use for testing
        
        Raises:
            ValueError: If data has not been generated
        """
        if self.u is None or self.y is None:
            raise ValueError(
                "Data not generated. Call generate_data() first."
            )
        
        # Build feature matrix
        self.X, self.Y = self.build_feature_matrix(self.u, self.y, lag=1)
        
        # Split into training and test sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.Y, test_size=test_size, shuffle=False,  # Keep time order
            random_state=self.seed
        )
        
        # Train Linear Regression model
        self.model = LinearRegression()
        self.model.fit(self.X_train, self.y_train)
        
        # Make predictions
        self.y_pred_train = self.model.predict(self.X_train)
        self.y_pred_test = self.model.predict(self.X_test)
        
        # Compute metrics
        self._compute_metrics()
    
    def _compute_metrics(self):
        """
        Compute performance metrics after model training.
        
        Metrics computed:
            - Training MSE and R² score
            - Test MSE and R² score
            - Model coefficients (identified system parameters)
        """
        # Training metrics
        mse_train = mean_squared_error(self.y_train, self.y_pred_train)
        r2_train = r2_score(self.y_train, self.y_pred_train)
        
        # Test metrics
        mse_test = mean_squared_error(self.y_test, self.y_pred_test)
        r2_test = r2_score(self.y_test, self.y_pred_test)
        
        # Extract identified parameters
        # Model: y = coef[0]*u + coef[1]*y_prev
        b_est = self.model.coef_[0]  # Input coefficient
        a_est = self.model.coef_[1]  # Feedback coefficient
        
        # Store metrics
        self.metrics = {
            'mse_train': mse_train,
            'r2_train': r2_train,
            'mse_test': mse_test,
            'r2_test': r2_test,
            'a_est': a_est,
            'b_est': b_est,
            'intercept': self.model.intercept_
        }
    
    def evaluate_and_plot(self, save_path='results/prediction_plot.png'):
        """
        Evaluate model and create visualization comparing real vs predicted output.
        
        Creates a figure with two subplots:
            1. Full time series comparison
            2. Zoomed view (first 100 samples) for detailed inspection
        
        Parameters:
            save_path (str): Path to save the plot image
        
        Raises:
            ValueError: If model has not been trained
        """
        if self.model is None:
            raise ValueError(
                "Model not trained. Call train() first."
            )
        
        # Reconstruct full predictions on all data for visualization
        y_pred_all = self.model.predict(self.X)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        time_steps = np.arange(len(y_pred_all))
        
        # Subplot 1: Full time series
        ax1 = axes[0]
        ax1.plot(time_steps, self.Y, 'b-', linewidth=2, label='Actual Output', alpha=0.8)
        ax1.plot(time_steps, y_pred_all, 'r--', linewidth=2, label='Predicted Output', alpha=0.8)
        ax1.set_xlabel('Time Step (k)', fontsize=11)
        ax1.set_ylabel('Output y(k)', fontsize=11)
        ax1.set_title('System Identification: Full Time Series Comparison', fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle=':')
        
        # Subplot 2: Zoomed view (first 100 steps)
        ax2 = axes[1]
        n_zoom = min(100, len(y_pred_all))
        zoom_steps = np.arange(n_zoom)
        
        ax2.plot(zoom_steps, self.Y[:n_zoom], 'b-', linewidth=2, label='Actual Output', alpha=0.8)
        ax2.plot(zoom_steps, y_pred_all[:n_zoom], 'r--', linewidth=2, label='Predicted Output', alpha=0.8)
        ax2.set_xlabel('Time Step (k)', fontsize=11)
        ax2.set_ylabel('Output y(k)', fontsize=11)
        ax2.set_title('Zoomed View: First 100 Time Steps', fontsize=12, fontweight='bold')
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle=':')
        
        # Adjust layout and save
        plt.tight_layout()
        
        # Create results directory if it doesn't exist
        save_path_obj = Path(save_path)
        save_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # Save plot
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")
        
        plt.close()
    
    def print_results(self):
        """
        Print comprehensive results summary to console.
        
        Displays:
            - True system parameters
            - Identified (estimated) system parameters
            - Training and test performance metrics
        """
        print("\n" + "="*60)
        print("Dynamic System Identification Results")
        print("="*60)
        
        print("\nTrue System Parameters:")
        print(f"  Damping coefficient (a):     {self.true_a:.4f}")
        print(f"  Gain coefficient (b):        {self.true_b:.4f}")
        
        print("\nIdentified Model Parameters:")
        print(f"  Estimated coefficient (a):   {self.metrics['a_est']:.4f}")
        print(f"  Estimated coefficient (b):   {self.metrics['b_est']:.4f}")
        print(f"  Model intercept:             {self.metrics['intercept']:.4f}")
        
        print("\nParameter Estimation Errors:")
        a_error = abs(self.metrics['a_est'] - self.true_a)
        b_error = abs(self.metrics['b_est'] - self.true_b)
        print(f"  |a_est - a_true|:            {a_error:.4f}")
        print(f"  |b_est - b_true|:            {b_error:.4f}")
        
        print("\nTraining Performance:")
        print(f"  MSE:                         {self.metrics['mse_train']:.6f}")
        print(f"  R² Score:                    {self.metrics['r2_train']:.6f}")
        
        print("\nTest Performance:")
        print(f"  MSE:                         {self.metrics['mse_test']:.6f}")
        print(f"  R² Score:                    {self.metrics['r2_test']:.6f}")
        
        print("\n" + "="*60)


def main():
    """
    Main execution function: Complete pipeline for system identification.
    
    Steps:
        1. Create system identifier
        2. Generate input-output data
        3. Train regression model
        4. Evaluate and visualize results
        5. Print summary report
    """
    print("\nInitializing Dynamic System Identification...")
    
    # Step 1: Initialize identifier with known system parameters
    identifier = DynamicSystemIdentifier(
        true_a=0.8,      # Feedback coefficient
        true_b=0.6,      # Input gain
        noise_std=0.05,  # Measurement noise
        seed=42           # For reproducibility
    )
    
    # Step 2: Generate synthetic data
    print("Generating input signal and simulating system...")
    u, y = identifier.generate_data(n_samples=500)
    print(f"  Generated {len(u)} samples")
    print(f"  Input signal range: [{u.min():.2f}, {u.max():.2f}]")
    print(f"  Output signal range: [{y.min():.4f}, {y.max():.4f}]")
    
    # Step 3: Train model
    print("\nTraining Linear Regression model...")
    identifier.train(test_size=0.3)
    print("  Model training completed")
    
    # Step 4: Evaluate and visualize
    print("\nGenerating visualization...")
    identifier.evaluate_and_plot(save_path='results/prediction_plot.png')
    
    # Step 5: Print results
    identifier.print_results()


if __name__ == '__main__':
    main()
