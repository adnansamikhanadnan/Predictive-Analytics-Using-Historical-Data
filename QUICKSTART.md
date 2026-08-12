# Quick Start Guide

## 1. Environment Setup

### Option A: Using Python Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Option B: Using Conda
```bash
conda create -n predictive-analytics python=3.9
conda activate predictive-analytics
pip install -r requirements.txt
```

## 2. Generate Sample Data

```bash
python src/generate_sample_data.py
```

This generates:
- `data/univariate_timeseries.csv` - Single variable time series
- `data/multivariate_timeseries.csv` - Multiple features with target

## 3. Run Main Pipeline

```bash
python main.py
```

This will:
1. Load preprocessed data
2. Train 4 regression models
3. Generate predictions
4. Evaluate model performance
5. Create visualizations
6. Save results to `outputs/`

## 4. Launch Web Dashboard

```bash
streamlit run app.py
```

The dashboard supports:
- Built-in real historical data (sunspots)
- CSV upload for your own historical data
- ARIMA forecasting controls
- Accuracy metrics and forecast visualization

## 5. Explore with Jupyter

```bash
jupyter notebook notebooks/exploration.ipynb
```

Interactive notebook includes:
- Data exploration and visualization
- Time series decomposition
- Model training and comparison
- Prediction analysis
- Confidence interval visualization

## 6. View Results

### Predictions
```bash
cat outputs/predictions.csv
```

### Metrics
```bash
cat outputs/model_metrics.csv
```

### Detailed Report
```bash
cat outputs/evaluation_report.txt
```

### Historical Forecast Report
```bash
cat outputs/historical_forecast_report.txt
```

### Visualizations
Check `outputs/plots/` for all generated plots:
- actual_vs_predicted.png
- residuals.png
- confidence_interval.png
- model_comparison.png
- feature_importance.png

## Project Structure

```
├── data/                          # Datasets
│   ├── univariate_timeseries.csv
│   └── multivariate_timeseries.csv
├── src/                           # Source code
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data cleaning & scaling
│   ├── model_training.py          # ML models
│   ├── evaluation_metrics.py      # Performance metrics
│   ├── visualization.py           # Plotting utilities
│   ├── historical_forecasting.py   # Real historical forecasting
│   └── generate_sample_data.py    # Data generation
├── notebooks/                     # Jupyter notebooks
│   └── exploration.ipynb
├── outputs/                       # Results directory
│   ├── predictions.csv
│   ├── model_metrics.csv
│   ├── evaluation_report.txt
│   └── plots/                     # Visualization files
├── models/                        # Saved model files
├── main.py                        # Main pipeline
├── app.py                         # Streamlit dashboard
├── requirements.txt               # Dependencies
├── README.md                      # Full documentation
└── QUICKSTART.md                  # This file
```

## Model Training Details

### Regression Models
- **Linear Regression**: Fast baseline model
- **Polynomial Regression**: Handles non-linear patterns
- **Random Forest**: Ensemble method with feature importance
- **Gradient Boosting**: Advanced ensemble technique

### Time Series Models (Optional)
- **ARIMA**: For seasonal patterns
- **LSTM**: Deep learning for complex sequences

## Customization

### Change Dataset
Edit `main.py` line with:
```python
data_file = 'data/your_data.csv'
```

### Adjust Train/Test Split
In `main.py`:
```python
X_train, X_test, y_train, y_test = preprocessor.train_test_split_timeseries(
    df, test_size=0.3  # Change to 0.3 for 70/30 split
)
```

### Enable Time Series Models
In `main.py`:
```python
models = train_multiple_models(
    X_train, y_train,
    include_timeseries=True,  # Enable ARIMA/LSTM
    data_for_arima=y_train
)
```

## Performance Metrics

| Metric | Description | Lower is Better |
|--------|-------------|-----------------|
| MAE | Mean Absolute Error | Yes |
| RMSE | Root Mean Squared Error | Yes |
| MSE | Mean Squared Error | Yes |
| R² | R-squared (0-1, higher is better) | No |
| MAPE | Mean Absolute Percentage Error | Yes |

## Troubleshooting

### Import Errors
```bash
pip install -r requirements.txt --upgrade
```

### Memory Issues
Reduce dataset size or use `test_size=0.3` in train-test split

### Visualization Errors
Ensure matplotlib display backend is set:
```python
import matplotlib
matplotlib.use('Agg')
```

## Next Steps

1. **Experiment with Parameters**: Adjust model hyperparameters in `src/model_training.py`
2. **Add Your Data**: Replace sample data with real datasets
3. **Feature Engineering**: Create new features in `data_preprocessing.py`
4. **Model Selection**: Focus on best performing models
5. **Deployment**: Export trained models for production use

## Additional Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Guide](https://pandas.pydata.org/docs/)
- [TensorFlow/Keras](https://www.tensorflow.org/)
- [Time Series Analysis](https://www.statsmodels.org/stable/tsa.html)
