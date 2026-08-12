# Predictive Analytics - Historical Data Forecasting

A comprehensive machine learning project for forecasting future trends using historical data with regression and time-series models.

## Features

- **Data Preprocessing**: Clean and normalize historical datasets
- **Multiple Models**: 
  - Linear Regression for trend analysis
  - ARIMA for time-series forecasting
  - LSTM Neural Networks for complex patterns
  - Polynomial Regression for non-linear trends
- **Model Evaluation**: Comprehensive metrics (MAE, RMSE, R², accuracy)
- **Visualization**: Interactive plots and trend analysis
- **Data-Driven Insights**: Actionable forecasting and trend analysis
- **Historical Forecasting**: Real historical sunspots dataset with ARIMA forecasting
- **Web Dashboard**: Streamlit app for interactive exploration

## Project Structure

```
├── data/                    # Historical and generated datasets
├── src/                     # Source code modules
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── evaluation_metrics.py
│   ├── visualization.py
│   └── historical_forecasting.py
├── models/                  # Saved trained models
├── notebooks/               # Jupyter notebooks for exploration
├── outputs/                 # Generated predictions and plots
├── requirements.txt         # Python dependencies
├── main.py                  # Main prediction script
└── app.py                   # Streamlit dashboard
```

## Installation

1. Create a Python virtual environment:
```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Sample Data
```bash
python src/generate_sample_data.py
```

### 2. Run Full Pipeline
```bash
python main.py
```

### 3. Launch the Dashboard
```bash
streamlit run app.py
```

### 4. Explore with Jupyter Notebook
```bash
jupyter notebook notebooks/exploration.ipynb
```

## Key Components

### Data Preprocessing (`src/data_preprocessing.py`)
- Handle missing values
- Normalize and scale features
- Train-test split
- Time-series specific preprocessing

### Model Training (`src/model_training.py`)
- Linear Regression
- Polynomial Regression
- ARIMA Models
- LSTM Neural Networks
- Ensemble methods

### Evaluation (`src/evaluation_metrics.py`)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Mean Absolute Percentage Error (MAPE)

### Visualization (`src/visualization.py`)
- Trend plots
- Prediction accuracy plots
- Residual analysis
- Forecast confidence intervals

## Expected Outcomes

- Understand regression and time-series forecasting
- Learn data preprocessing techniques
- Evaluate model performance
- Create data-driven predictions
- Visualize trends and forecasts

## Results

After running the pipeline, check:
- `outputs/predictions.csv` - Forecasted values
- `outputs/metrics.txt` - Model performance metrics
- `outputs/plots/` - Visualization files
- `outputs/historical_forecast.csv` - ARIMA forecast results
- `outputs/historical_forecast_report.txt` - Historical forecast metrics

## Technologies Used

- Python 3.x
- Pandas & NumPy (data manipulation)
- Scikit-learn (ML models)
- TensorFlow/Keras (neural networks)
- Statsmodels (time-series)
- Matplotlib & Seaborn (visualization)

## Learning Goals

✓ Predictive modeling concepts
✓ Time-series analysis
✓ Model evaluation and selection
✓ Feature engineering
✓ Data visualization techniques
✓ Production workflow automation
