# Dynamic System Identification using Machine Learning

## Overview

This project implements **dynamic system identification** using machine learning techniques, specifically Linear Regression. The pipeline generates synthetic data from a first-order linear system, trains a model to identify system parameters, and evaluates prediction accuracy.

### System Model

The underlying system is modeled as a first-order discrete-time linear system:

```
y(k) = a·y(k-1) + b·u(k) + w(k)
```

Where:
- `y(k)` = output at time step k
- `u(k)` = binary input signal at time step k
- `a` = damping/feedback coefficient (stability parameter)
- `b` = input gain coefficient
- `w(k)` = measurement noise

## Project Structure

```
dynamic-system-ml/
├── README.md                      # Project documentation
├── requirements.txt               # Python dependencies
├── src/
│   └── dynamic_system_ml.py       # Main implementation
├── results/
│   ├── README.md                  # Results directory guide
│   └── prediction_plot.png        # Generated prediction visualization
└── notebooks/
    └── README.md                  # Jupyter notebooks guide
```

## Installation

### Prerequisites
- Python 3.7+
- pip package manager

### Setup

1. **Clone the repository** (or navigate to project directory)

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

## Usage

### Run the Complete Pipeline

```bash
python src/dynamic_system_ml.py
```

This will:
1. Generate 500 binary input samples
2. Simulate the first-order system
3. Build feature matrix from input-output data
4. Train a Linear Regression model
5. Evaluate on test set
6. Generate visualization with dual subplots
7. Save plot to `results/prediction_plot.png`

### Sample Output

```
========================================
Dynamic System Identification Results
========================================

System Parameters:
  True damping coefficient (a): 0.800
  True gain coefficient (b): 0.600

Identified Model:
  Learned coefficient (a_est): 0.795 ± 0.015
  Learned coefficient (b_est): 0.605 ± 0.012

Performance Metrics:
  Training MSE: 0.0082
  Test MSE: 0.0095
  Test R² Score: 0.9847

Plot saved to: results/prediction_plot.png
========================================
```

## Methodology

### 1. Binary Input Generation

- **Type**: Binary random signal u(t) ∈ {0, 1}
- **Generation**: Bernoulli process with switching probability
- **Purpose**: Excites system dynamics across frequency spectrum

### 2. System Simulation

- **Type**: First-order discrete LTI system
- **Implementation**: Recursive state-space simulation
- **Noise**: Optional Gaussian measurement noise

### 3. Feature Engineering

- **Features**: Input u(t) and previous output y(t-1)
- **Target**: Current output y(t)
- **Design**: Captures system memory and input influence

### 4. Model Training

- **Algorithm**: Ordinary Least Squares (OLS) Linear Regression
- **Library**: scikit-learn
- **Split**: 70% training, 30% test
- **Regularization**: Optional L2 (Ridge) or L1 (Lasso)

### 5. Evaluation

- **Metrics**:
  - Mean Squared Error (MSE)
  - R² Coefficient of Determination
  - Residual Analysis

### 6. Visualization

- **Subplot 1**: Full time series comparison
- **Subplot 2**: Zoomed view (first 100 steps) for detailed inspection
- **Features**: Actual vs. predicted output, legend, grid

## Implementation Details

### Class: `DynamicSystemIdentifier`

**Key Methods:**

```python
# Initialize system parameters
identifier = DynamicSystemIdentifier(true_a=0.8, true_b=0.6, seed=42)

# Generate signals
u, y = identifier.generate_data(n_samples=500)

# Train model
identifier.train(test_size=0.3)

# Evaluate and visualize
identifier.evaluate_and_plot(save_path='results/prediction_plot.png')
```

**Parameters:**

- `true_a` (float): True system damping coefficient [0, 1)
- `true_b` (float): True system gain coefficient
- `noise_std` (float): Measurement noise standard deviation
- `seed` (int): Random seed for reproducibility

## Performance Considerations

### Model Accuracy
- Depends on:
  - Signal-to-noise ratio (SNR)
  - Input signal richness (excitation)
  - Model order (ARX structure)
  - Sample size

### Expected Results
- **Low-noise regime**: R² > 0.98, MSE < 0.01
- **High-noise regime**: R² > 0.90, MSE < 0.05

## Extensions

Potential improvements:
1. **Higher-order systems**: ARX(p,q) models with multiple lags
2. **Nonlinear systems**: Polynomial or neural network features
3. **Adaptive identification**: Online learning algorithms (RLS, Kalman filter)
4. **Cross-validation**: k-fold validation for robustness
5. **Regularization**: Ridge/Lasso for parameter estimation
6. **Hyperparameter tuning**: Grid search over model complexity

## References

- Ljung, L. (1999). *System Identification: Theory for the User*. Prentice Hall.
- Söderström, T. & Stoica, P. (1989). *System Identification*. Prentice Hall.
- scikit-learn documentation: https://scikit-learn.org/

## License

MIT License

## Contact

For questions or issues, please open a GitHub issue.
