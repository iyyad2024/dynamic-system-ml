# Results Directory

This directory contains outputs from the dynamic system identification pipeline.

## Contents

### `prediction_plot.png`

Visualization comparing actual vs predicted system output:

- **Top subplot**: Full time series over all 500 samples
- **Bottom subplot**: Zoomed view of first 100 time steps for detailed inspection

**Interpretation:**
- Blue solid line: Actual system output y(t)
- Red dashed line: Model-predicted output ŷ(t)
- Close alignment indicates successful parameter identification

## Running the Pipeline

To regenerate results:

```bash
python src/dynamic_system_ml.py
```

This will overwrite `prediction_plot.png` with new results.

## Performance Metrics

Console output includes:

- **True parameters**: a=0.8, b=0.6 (system ground truth)
- **Estimated parameters**: â, b̂ (identified by the model)
- **Estimation errors**: |â - a|, |b̂ - b|
- **MSE (Mean Squared Error)**: Training and test
- **R² Score**: Coefficient of determination (0-1, higher is better)

## Next Steps

1. **Analyze residuals**: Check if prediction errors are random/unbiased
2. **Try higher-order models**: Add more lagged terms for better fit
3. **Tune noise level**: Experiment with `noise_std` parameter
4. **Validate on test set**: Ensure generalization to unseen data
