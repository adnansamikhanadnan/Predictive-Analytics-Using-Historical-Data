import os

import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

from src.evaluation_metrics import ModelEvaluator
from src.historical_forecasting import (
    create_lagged_regression_dataset,
    load_builtin_historical_dataset,
    load_historical_dataframe,
    recursive_regression_forecast,
    split_lagged_dataset,
    train_arima_forecast,
)
from src.visualization import TrendVisualizer


st.set_page_config(page_title='Predictive Analytics Forecasting', layout='wide')

st.title('Predictive Analytics Using Historical Data')
st.write('Build regression and time-series forecasts from historical data, evaluate accuracy, and visualize the trend.')

dataset_choice = st.sidebar.selectbox('Dataset source', ['Built-in sunspots', 'Upload CSV'])
test_size = st.sidebar.slider('Test split', 0.1, 0.4, 0.2, 0.05)
forecast_steps = st.sidebar.number_input('Forecast steps', min_value=1, max_value=240, value=24)
arima_p = st.sidebar.number_input('ARIMA p', min_value=0, max_value=10, value=1)
arima_d = st.sidebar.number_input('ARIMA d', min_value=0, max_value=5, value=1)
arima_q = st.sidebar.number_input('ARIMA q', min_value=0, max_value=10, value=1)

uploaded_df = None
date_col = None
target_col = None

if dataset_choice == 'Upload CSV':
    uploaded_file = st.file_uploader('Upload a CSV with date and target columns', type=['csv'])
    if uploaded_file is not None:
        uploaded_df = pd.read_csv(uploaded_file)
        st.sidebar.caption('Select columns from your uploaded file')
        date_col = st.sidebar.selectbox('Date column', uploaded_df.columns)
        target_col = st.sidebar.selectbox('Target column', [col for col in uploaded_df.columns if col != date_col])


def load_dataset():
    if dataset_choice == 'Built-in sunspots':
        return load_builtin_historical_dataset('sunspots')
    if uploaded_df is None or date_col is None or target_col is None:
        return None
    return load_historical_dataframe(uploaded_df, date_col, target_col)


data = load_dataset()

if data is None:
    st.info('Upload a CSV to continue, or use the built-in sunspots dataset.')
    st.stop()

st.subheader('Historical Data')
st.dataframe(data.head(20), use_container_width=True)

lag_count = 6
lagged_df = create_lagged_regression_dataset(data, target_col='Value', lag_count=lag_count)
lagged_train_df, lagged_test_df = split_lagged_dataset(lagged_df, test_size=test_size)

train_cutoff_date = pd.to_datetime(lagged_train_df['Date'].iloc[-1])
arima_train_df = data[data['Date'] <= train_cutoff_date].copy()
arima_test_df = data[data['Date'] > train_cutoff_date].copy()
arima_forecast_horizon = min(int(forecast_steps), len(arima_test_df), len(lagged_test_df))

feature_columns = [column for column in lagged_df.columns if column.startswith('lag_')]
X_train = lagged_train_df[feature_columns].values
X_test = lagged_test_df[feature_columns].values
y_train = lagged_train_df['Value'].values
y_test = lagged_test_df['Value'].values

arima_result = train_arima_forecast(
    arima_train_df,
    arima_test_df,
    target_col='Value',
    order=(int(arima_p), int(arima_d), int(arima_q)),
    forecast_horizon=arima_forecast_horizon,
)

lagged_model = LinearRegression()
lagged_model.fit(X_train, y_train)
lagged_forecast = recursive_regression_forecast(
    lagged_model,
    lagged_train_df['Value'].values[-lag_count:],
    steps=len(y_test),
)

compare_horizon = min(len(arima_result['actual']), len(arima_result['forecast']), len(lagged_forecast), len(y_test))
arima_actual = arima_result['actual'][:compare_horizon]
arima_forecast = arima_result['forecast'][:compare_horizon]
lagged_actual = y_test[:compare_horizon]
lagged_forecast = lagged_forecast[:compare_horizon]

evaluator = ModelEvaluator()
comparison_metrics = {
    'ARIMA': evaluator.evaluate_model(arima_actual, arima_forecast, 'ARIMA Forecast', arima_result['train_values']),
    'Lagged Regression': evaluator.evaluate_model(lagged_actual, lagged_forecast, 'Lagged Regression Forecast', y_train),
}

st.subheader('Model Comparison')
metric_cols = st.columns(2)
with metric_cols[0]:
    st.metric('ARIMA RMSE', f"{comparison_metrics['ARIMA']['RMSE']:.3f}")
    st.metric('ARIMA R²', f"{comparison_metrics['ARIMA']['R²']:.3f}")
with metric_cols[1]:
    st.metric('Lagged Regression RMSE', f"{comparison_metrics['Lagged Regression']['RMSE']:.3f}")
    st.metric('Lagged Regression R²', f"{comparison_metrics['Lagged Regression']['R²']:.3f}")

st.subheader('Forecast Visualization')
visualizer = TrendVisualizer(output_dir='outputs/plots')
comparison_predictions = {
    'ARIMA Forecast': arima_forecast,
    'Lagged Regression Forecast': lagged_forecast,
}
visualizer.plot_forecast_series(
    arima_result['train_values'],
    arima_actual,
    arima_forecast,
    title='Historical Forecast Dashboard - ARIMA',
    save_name='dashboard_arima_forecast.png',
)

visualizer.plot_multiple_models(
    arima_result['actual'],
    comparison_predictions,
    title='ARIMA vs Lagged Regression Forecasts',
    save_name='dashboard_comparison.png',
)

st.image(os.path.join('outputs', 'plots', 'dashboard_comparison.png'))

st.subheader('Forecast Table')
forecast_table = pd.DataFrame({
    'Date': arima_result['results_df']['Date'].values[:compare_horizon],
    'Actual': arima_actual,
    'ARIMA Forecast': arima_forecast,
    'Lagged Regression Forecast': lagged_forecast,
})
forecast_table['ARIMA Error'] = forecast_table['Actual'] - forecast_table['ARIMA Forecast']
forecast_table['Lagged Regression Error'] = forecast_table['Actual'] - forecast_table['Lagged Regression Forecast']
st.dataframe(forecast_table, use_container_width=True)

csv_bytes = forecast_table.to_csv(index=False).encode('utf-8')
st.download_button('Download forecast CSV', data=csv_bytes, file_name='historical_forecast_comparison.csv', mime='text/csv')