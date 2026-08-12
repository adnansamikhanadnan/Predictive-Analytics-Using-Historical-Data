"""
Historical Forecasting Module
Loads real historical data and produces future forecasts with ARIMA.
"""

import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA


def load_builtin_historical_dataset(name='sunspots'):
    """
    Load a built-in real historical dataset.

    Parameters:
    -----------
    name : str
        Dataset name. Currently supports 'sunspots'.

    Returns:
    --------
    pandas.DataFrame
    """
    if name != 'sunspots':
        raise ValueError("Only 'sunspots' is supported in the built-in loader.")

    from statsmodels.datasets import sunspots

    data = sunspots.load_pandas().data.copy()
    data['Date'] = pd.to_datetime(data['YEAR'].astype(int).astype(str), format='%Y')
    data = data.rename(columns={'SUNACTIVITY': 'Value'})[['Date', 'Value']]
    data = data.sort_values('Date').reset_index(drop=True)
    return data


def load_historical_dataframe(df, date_col, target_col):
    """
    Prepare a user-provided historical dataframe for forecasting.
    """
    prepared = df.copy()
    prepared[date_col] = pd.to_datetime(prepared[date_col])
    prepared = prepared.sort_values(date_col).reset_index(drop=True)
    return prepared[[date_col, target_col]].rename(columns={date_col: 'Date', target_col: 'Value'})


def load_historical_csv(filepath, date_col, target_col):
    """
    Load a user-provided historical CSV file.
    """
    df = pd.read_csv(filepath)
    return load_historical_dataframe(df, date_col, target_col)


def split_historical_series(df, test_size=0.2, target_col='Value'):
    """
    Split a historical time series into train and test sets while preserving order.
    """
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def create_lagged_regression_dataset(df, target_col='Value', lag_count=6):
    """
    Convert a univariate historical series into a supervised regression dataset.

    Parameters:
    -----------
    df : pandas.DataFrame
        Historical dataframe with a Date column and target column.
    target_col : str
        Target column name.
    lag_count : int
        Number of lag observations to use as features.

    Returns:
    --------
    pandas.DataFrame
        Dataframe containing the target, date, and lag features.
    """
    if 'Date' not in df.columns:
        raise ValueError("The dataframe must contain a 'Date' column.")

    lagged_df = df[['Date', target_col]].copy().reset_index(drop=True)

    for lag in range(1, lag_count + 1):
        lagged_df[f'lag_{lag}'] = lagged_df[target_col].shift(lag)

    lagged_df = lagged_df.dropna().reset_index(drop=True)
    return lagged_df


def split_lagged_dataset(lagged_df, test_size=0.2):
    """
    Split a lagged supervised dataset into train and test sets while preserving order.
    """
    split_idx = int(len(lagged_df) * (1 - test_size))
    train_df = lagged_df.iloc[:split_idx].copy()
    test_df = lagged_df.iloc[split_idx:].copy()
    return train_df, test_df


def recursive_regression_forecast(model, recent_values, steps, poly_features=None):
    """
    Forecast future values recursively using a regression model trained on lag features.

    Parameters:
    -----------
    model : fitted regression model or model dictionary
        Trained model.
    recent_values : array-like
        Most recent observed values in chronological order.
    steps : int
        Number of future steps to forecast.
    poly_features : PolynomialFeatures, optional
        Polynomial feature transformer if the model is polynomial regression.

    Returns:
    --------
    numpy.ndarray
        Forecast values.
    """
    history = list(np.asarray(recent_values, dtype=float))
    lag_count = len(history)
    forecasts = []

    for _ in range(steps):
        feature_row = np.array(history[-lag_count:][::-1], dtype=float).reshape(1, -1)

        if poly_features is not None:
            feature_row = poly_features.transform(feature_row)
            next_value = model.predict(feature_row)[0]
        else:
            next_value = model.predict(feature_row)[0]

        forecasts.append(float(next_value))
        history.append(float(next_value))

    return np.asarray(forecasts)


def train_arima_forecast(train_df, test_df, target_col='Value', order=(1, 1, 1), forecast_horizon=None):
    """
    Fit ARIMA on historical data and forecast the future horizon.
    """
    train_values = train_df[target_col].astype(float).to_numpy()
    actual_future = test_df[target_col].astype(float).to_numpy()
    forecast_horizon = forecast_horizon or len(actual_future)

    model = ARIMA(train_values, order=order)
    fitted_model = model.fit()
    forecast = fitted_model.forecast(steps=forecast_horizon)

    results_df = pd.DataFrame({
        'Date': test_df['Date'].values[:forecast_horizon],
        'Actual': actual_future[:forecast_horizon],
        'Forecast': np.asarray(forecast)
    })

    return {
        'model': fitted_model,
        'train_values': train_values,
        'actual': actual_future[:forecast_horizon],
        'forecast': np.asarray(forecast),
        'results_df': results_df,
    }