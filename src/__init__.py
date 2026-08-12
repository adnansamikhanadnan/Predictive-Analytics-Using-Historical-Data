"""
Predictive Analytics Package
Forecasting and trend analysis using multiple machine learning models
"""

__version__ = '1.0.0'
__author__ = 'Internship Team'

from .data_preprocessing import DataPreprocessor, load_and_preprocess
from .model_training import RegressionModels, TimeSeriesModels, ModelPredictor
from .evaluation_metrics import ModelEvaluator, RegressionMetrics, ForecastAccuracy
from .visualization import TrendVisualizer

__all__ = [
    'DataPreprocessor',
    'load_and_preprocess',
    'RegressionModels',
    'TimeSeriesModels',
    'ModelPredictor',
    'ModelEvaluator',
    'RegressionMetrics',
    'ForecastAccuracy',
    'TrendVisualizer'
]
