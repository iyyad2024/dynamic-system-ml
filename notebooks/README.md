# Jupyter Notebooks

This directory is designated for interactive Jupyter notebooks exploring the system identification pipeline.

## Usage

Start Jupyter:

```bash
jupyter notebook
```

## Example Notebooks to Create

### 1. `01_system_simulation.ipynb`

Explore system dynamics interactively:
- Vary parameters a, b and observe output
- Visualize phase plane and frequency response
- Experiment with different input signals

### 2. `02_model_training.ipynb`

Step-by-step model training:
- Load data and build features
- Train regression model
- Plot learning curves
- Hyperparameter sensitivity analysis

### 3. `03_identification_analysis.ipynb`

Deep dive into identification results:
- Compare true vs estimated parameters
- Residual analysis
- Uncertainty quantification
- Cross-validation results

## Tips

- Use `%matplotlib inline` for inline plots
- Use `%timeit` to benchmark model training
- Document findings with markdown cells
- Use widgets (`ipywidgets`) for interactive parameter exploration
