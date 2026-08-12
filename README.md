# 📈 Predictive Analytics & Time-Series Forecasting System

<p align="center">
  <strong>Machine Learning • Time-Series Forecasting • Model Evaluation • Streamlit</strong>
</p>

> An end-to-end predictive analytics project for loading historical data, preprocessing time-series data, training multiple forecasting models, evaluating predictions, comparing model performance, and visualizing future trends.

## 🚀 Project Overview

This project provides a reusable **Predictive Analytics Forecasting System** built with Python. It supports both a command-line workflow and an interactive **Streamlit dashboard**.

The system can work with the built-in **Sunspots historical dataset** or a user-uploaded CSV containing a date column and target column. The application prepares historical data, creates lag-based features, trains forecasting models, evaluates predictions using statistical metrics, compares forecasts, and visualizes the results.

The Streamlit application exposes controls for **test split, forecast horizon, and ARIMA `(p, d, q)` parameters**, then displays model metrics, forecast comparisons, a forecast table, and a downloadable CSV. The implementation is defined in `app.py`.

## 🎯 Key Objectives

- Build an end-to-end forecasting pipeline.
- Support historical and user-uploaded time-series data.
- Clean and prepare data before modeling.
- Create lag-based supervised-learning datasets.
- Train regression and time-series forecasting models.
- Compare predictions using multiple evaluation metrics.
- Visualize actual vs. predicted values and model comparisons.
- Provide an interactive Streamlit interface.
- Export forecast comparison results as CSV.

## 🧠 Models Implemented

The model-training module includes:

- **Linear Regression**
- **Polynomial Regression**
- **Random Forest Regression**
- **Gradient Boosting Regression**
- **ARIMA**
- **LSTM Neural Network**

The historical forecasting module also supports **recursive lagged-regression forecasting** and ARIMA forecasting. Model availability for ARIMA and LSTM depends on their respective dependencies.

## 🔄 Project Workflow

```text
                ┌─────────────────────┐
                │ Historical / CSV Data│
                └──────────┬──────────┘
                           ↓
                ┌─────────────────────┐
                │ Data Preprocessing  │
                │ Missing Values       │
                │ Outliers / Scaling   │
                └──────────┬──────────┘
                           ↓
                ┌─────────────────────┐
                │ Feature Engineering │
                │ Lag Features / Split│
                └──────────┬──────────┘
                           ↓
          ┌────────────────┴────────────────┐
          ↓                                 ↓
 ┌──────────────────┐              ┌──────────────────┐
 │ Regression Models│              │ Time-Series      │
 │ Linear / Poly    │              │ ARIMA / LSTM     │
 │ RF / Gradient    │              │                  │
 └────────┬─────────┘              └────────┬─────────┘
          └────────────────┬────────────────┘
                           ↓
                ┌─────────────────────┐
                │ Model Evaluation    │
                │ MAE / RMSE / MSE    │
                │ R² / MAPE / RMSSE   │
                └──────────┬──────────┘
                           ↓
                ┌─────────────────────┐
                │ Model Comparison     │
                │ Best Model by RMSE   │
                └──────────┬──────────┘
                           ↓
                ┌─────────────────────┐
                │ Visualization        │
                │ Forecasts / Errors   │
                │ Confidence Interval  │
                └─────────────────────┘
```

## 🖥️ Streamlit Dashboard

Run the interactive application with:

```bash
streamlit run app.py
```

The dashboard provides:

- Built-in **Sunspots** dataset option
- CSV upload option
- Date-column selection
- Target-column selection
- Test-size control from **0.10 to 0.40**
- Forecast-step control from **1 to 240**
- ARIMA `p`, `d`, and `q` controls
- Historical data preview
- ARIMA vs. Lagged Regression comparison
- RMSE and R² metrics
- Forecast visualizations
- Forecast comparison table
- Downloadable forecast CSV

The application uses a **6-lag regression setup** for the historical forecasting comparison.

## 📊 Evaluation Metrics

The project evaluates models using:

| Metric | Purpose |
|---|---|
| **MAE** | Average absolute prediction error |
| **RMSE** | Penalizes larger prediction errors |
| **MSE** | Mean squared prediction error |
| **R²** | Measures explained variance |
| **MAPE** | Percentage-based prediction error |
| **RMSSE** | Scaled time-series error |
| **Directional Accuracy** | Measures correctness of predicted direction |
| **SMAPE** | Symmetric percentage error |
| **Theil's U** | Forecast accuracy comparison |

The evaluation module can compare multiple models and select the **best model using RMSE**, where lower RMSE is preferred.

## 🧹 Data Preprocessing

The preprocessing module supports:

- Missing-value handling
  - Forward fill
  - Backward fill
  - Interpolation
  - Dropping missing rows
- Outlier detection using:
  - IQR
  - Z-score
- Outlier removal
- Min-Max normalization
- Standard scaling
- Time-series train/test splitting while preserving temporal order
- LSTM sequence creation

## 📅 Historical Forecasting

The forecasting module supports:

- Built-in Statsmodels **Sunspots** data
- User-provided historical DataFrames
- CSV historical data
- Chronological train/test splitting
- Lag-feature generation
- Recursive regression forecasting
- ARIMA forecasting

For user-uploaded historical data, the application converts the selected date column to datetime, sorts the data chronologically, and maps the selected target to the forecasting pipeline.

## 📈 Visualization

The visualization module generates plots including:

- Actual vs. Predicted values
- Residual analysis
- Prediction confidence intervals
- Multiple-model forecast comparison
- Model metrics comparison
- Feature importance for tree-based models

Plots are saved under:

```text
outputs/plots/
```

The Streamlit dashboard also displays the model comparison visualization and provides a downloadable forecast table.

## 🧪 Sample Data

The project includes utilities for generating synthetic time-series datasets.

The sample generator creates:

- **Univariate time-series data**
- **Multivariate time-series data**

The generated series can include:

- Trend
- Annual seasonality
- Weekly patterns
- Random noise

The default sample generator creates **200 observations**.

## 📂 Project Structure

```text
Predictive-Analytics-Forecasting/
│
├── app.py
├── main(2).py
├── requirements(1).txt
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── evaluation_metrics.py
│   ├── generate_sample_data.py
│   ├── historical_forecasting.py
│   ├── model_training.py
│   └── visualization.py
│
├── data/
│   ├── univariate_timeseries.csv
│   └── multivariate_timeseries.csv
│
└── outputs/
    └── plots/
```

> If the repository uses different folder names, update the structure above to match the final GitHub layout.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd Predictive-Analytics-Forecasting
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements(1).txt
```

The supplied requirements include **NumPy, Pandas, Scikit-learn, Statsmodels, Matplotlib, Seaborn, TensorFlow, Jupyter, and Streamlit**.

## ▶️ Run the Command-Line Pipeline

```bash
python "main(2).py"
```

To use the generated multivariate sample dataset:

```bash
python "main(2).py" --use-sample-data
```

Available command-line options include:

```text
--use-sample-data
--test-size
--lag-count
--forecast-steps
```

The pipeline follows six major stages:

```text
1. Data Loading
2. Data Preparation
3. Model Training
4. Prediction Generation
5. Model Evaluation
6. Visualization
```

## 📌 Example Model Evaluation Output

The command-line pipeline reports:

```text
MAE
RMSE
R²
```

It also creates a model comparison table sorted by RMSE and identifies the best model according to the selected metric.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Time Series | Statsmodels / ARIMA |
| Deep Learning | TensorFlow / Keras / LSTM |
| Visualization | Matplotlib, Seaborn |
| Web App | Streamlit |
| Notebook Support | Jupyter |
| Data | CSV / Historical Time-Series |

## 💼 Recruiter Value

This project demonstrates practical skills across the complete machine-learning workflow:

**Data Engineering → Feature Engineering → Model Training → Forecasting → Evaluation → Visualization → Deployment-ready UI**

It showcases experience with **Python, supervised learning, time-series forecasting, ARIMA, LSTM, regression models, model evaluation, data preprocessing, visualization, and Streamlit application development**.

## 🔮 Future Improvements

- Add automated hyperparameter tuning.
- Add cross-validation strategies for time-series data.
- Add Prophet or other forecasting approaches.
- Add automated model selection.
- Add experiment tracking.
- Add Docker deployment.
- Add cloud deployment for the Streamlit application.
- Add authentication and production monitoring.
- Add automated retraining pipelines.

## 👨‍💻 Author

**Adnan Sami**  
B.Tech — Artificial Intelligence & Data Science

**Focus Areas:** Artificial Intelligence • Machine Learning • Data Analytics • Predictive Analytics • Generative AI

---

⭐ **If this project helped you, consider giving the repository a star.**
