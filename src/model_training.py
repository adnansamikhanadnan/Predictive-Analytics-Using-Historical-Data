"""
Model Training Module
Implements multiple forecasting models: Linear Regression, Polynomial Regression,
ARIMA, and LSTM Neural Networks
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.arima.model import ARIMA
    STATSMODELS_AVAILABLE = True
except:
    STATSMODELS_AVAILABLE = False

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except:
    TENSORFLOW_AVAILABLE = False


class RegressionModels:
    """Container for regression-based forecasting models"""
    
    @staticmethod
    def linear_regression(X_train, y_train):
        """
        Train linear regression model
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training features
        y_train : numpy.ndarray
            Training targets
        
        Returns:
        --------
        sklearn.linear_model.LinearRegression : Trained model
        """
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model
    
    @staticmethod
    def polynomial_regression(X_train, y_train, degree=2):
        """
        Train polynomial regression model
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training features
        y_train : numpy.ndarray
            Training targets
        degree : int
            Polynomial degree
        
        Returns:
        --------
        dict : {'poly_features': PolynomialFeatures, 'model': LinearRegression}
        """
        poly_features = PolynomialFeatures(degree=degree)
        X_train_poly = poly_features.fit_transform(X_train)
        
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        
        return {'poly_features': poly_features, 'model': model}
    
    @staticmethod
    def random_forest_regression(X_train, y_train, n_estimators=100, max_depth=10):
        """
        Train Random Forest regressor
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training features
        y_train : numpy.ndarray
            Training targets
        n_estimators : int
            Number of trees
        max_depth : int
            Maximum tree depth
        
        Returns:
        --------
        sklearn.ensemble.RandomForestRegressor : Trained model
        """
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        return model
    
    @staticmethod
    def gradient_boosting_regression(X_train, y_train, n_estimators=100, 
                                     learning_rate=0.1, max_depth=5):
        """
        Train Gradient Boosting regressor
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training features
        y_train : numpy.ndarray
            Training targets
        n_estimators : int
            Number of boosting stages
        learning_rate : float
            Learning rate
        max_depth : int
            Maximum tree depth
        
        Returns:
        --------
        sklearn.ensemble.GradientBoostingRegressor : Trained model
        """
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(X_train, y_train)
        return model


class TimeSeriesModels:
    """Container for time-series specific forecasting models"""
    
    @staticmethod
    def arima_model(data, order=(1, 1, 1)):
        """
        Train ARIMA model for time-series forecasting
        
        Parameters:
        -----------
        data : array-like
            Time-series data
        order : tuple
            (p, d, q) ARIMA parameters
        
        Returns:
        --------
        statsmodels.tsa.arima.model.ARIMAResults : Fitted model
        """
        if not STATSMODELS_AVAILABLE:
            raise ImportError("statsmodels is required for ARIMA. Install: pip install statsmodels")
        
        try:
            model = ARIMA(data, order=order)
            fitted_model = model.fit()
            return fitted_model
        except Exception as e:
            print(f"ARIMA fitting failed: {e}")
            return None
    
    @staticmethod
    def lstm_model(X_train, y_train, X_val=None, y_val=None, 
                   epochs=50, batch_size=32, lstm_units=50):
        """
        Train LSTM neural network for time-series
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training sequences (shape: samples, timesteps, features)
        y_train : numpy.ndarray
            Training targets
        X_val : numpy.ndarray
            Validation sequences (optional)
        y_val : numpy.ndarray
            Validation targets (optional)
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        lstm_units : int
            Number of LSTM units
        
        Returns:
        --------
        tensorflow.keras.models.Sequential : Trained LSTM model
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM. Install: pip install tensorflow")
        
        model = Sequential([
            LSTM(lstm_units, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
            Dropout(0.2),
            LSTM(lstm_units, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            verbose=1
        )
        
        return model, history


class ModelPredictor:
    """Unified prediction interface for all models"""
    
    @staticmethod
    def predict_regression(model, X_test):
        """Make predictions with regression model"""
        return model.predict(X_test)
    
    @staticmethod
    def predict_polynomial(model_dict, X_test):
        """Make predictions with polynomial regression"""
        X_test_poly = model_dict['poly_features'].transform(X_test)
        return model_dict['model'].predict(X_test_poly)
    
    @staticmethod
    def predict_arima(model, steps=10):
        """
        Make future predictions with ARIMA
        
        Parameters:
        -----------
        model : ARIMAResults
            Fitted ARIMA model
        steps : int
            Number of steps to forecast
        
        Returns:
        --------
        numpy.ndarray : Forecasted values
        """
        if model is None:
            return None
        forecast = model.get_forecast(steps=steps)
        return forecast.predicted_mean.values
    
    @staticmethod
    def predict_lstm(model, X_test):
        """Make predictions with LSTM model"""
        return model.predict(X_test)


def train_multiple_models(X_train, y_train, X_test=None, y_test=None, 
                         include_timeseries=False, data_for_arima=None):
    """
    Train multiple models and return results
    
    Parameters:
    -----------
    X_train : numpy.ndarray
        Training features
    y_train : numpy.ndarray
        Training targets
    X_test : numpy.ndarray
        Test features (optional)
    y_test : numpy.ndarray
        Test targets (optional)
    include_timeseries : bool
        Whether to train time-series models
    data_for_arima : array-like
        Original time-series data for ARIMA
    
    Returns:
    --------
    dict : Trained models {'linear': model, 'polynomial': model, etc.}
    """
    models = {}
    
    # Regression models
    print("Training Linear Regression...")
    models['linear'] = RegressionModels.linear_regression(X_train, y_train)
    
    print("Training Polynomial Regression...")
    models['polynomial'] = RegressionModels.polynomial_regression(X_train, y_train, degree=2)
    
    print("Training Random Forest...")
    models['random_forest'] = RegressionModels.random_forest_regression(X_train, y_train)
    
    print("Training Gradient Boosting...")
    models['gradient_boosting'] = RegressionModels.gradient_boosting_regression(X_train, y_train)
    
    # Time-series models
    if include_timeseries:
        if data_for_arima is not None and STATSMODELS_AVAILABLE:
            print("Training ARIMA...")
            models['arima'] = TimeSeriesModels.arima_model(data_for_arima, order=(1, 1, 1))
        
        if TENSORFLOW_AVAILABLE and X_train.ndim >= 2:
            print("Training LSTM...")
            try:
                models['lstm'], models['lstm_history'] = TimeSeriesModels.lstm_model(
                    X_train, y_train, epochs=20, batch_size=32
                )
            except Exception as e:
                print(f"LSTM training failed: {e}")
    
    return models
