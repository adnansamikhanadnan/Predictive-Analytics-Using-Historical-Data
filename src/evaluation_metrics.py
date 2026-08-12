"""
Evaluation Metrics Module
Calculates various performance metrics for regression and time-series models
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


class RegressionMetrics:
    """Metrics for regression model evaluation"""
    
    @staticmethod
    def mae(y_true, y_pred):
        """Mean Absolute Error"""
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def rmse(y_true, y_pred):
        """Root Mean Squared Error"""
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def mse(y_true, y_pred):
        """Mean Squared Error"""
        return mean_squared_error(y_true, y_pred)
    
    @staticmethod
    def mape(y_true, y_pred):
        """Mean Absolute Percentage Error"""
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    @staticmethod
    def r2(y_true, y_pred):
        """R² Score"""
        return r2_score(y_true, y_pred)
    
    @staticmethod
    def rmsse(y_true, y_pred, y_train):
        """Root Mean Squared Scaled Error (useful for time-series)"""
        numerator = np.sqrt(np.mean((y_true - y_pred) ** 2))
        denominator = np.sqrt(np.mean((y_train[1:] - y_train[:-1]) ** 2))
        return numerator / denominator if denominator != 0 else 0
    
    @staticmethod
    def calculate_residuals(y_true, y_pred):
        """Calculate residuals"""
        return y_true - y_pred
    
    @staticmethod
    def mean_residual(residuals):
        """Mean of residuals"""
        return np.mean(residuals)
    
    @staticmethod
    def std_residual(residuals):
        """Standard deviation of residuals"""
        return np.std(residuals)


class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    @staticmethod
    def evaluate_model(y_true, y_pred, model_name='Model', y_train=None):
        """
        Comprehensive evaluation of a single model
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        model_name : str
            Name of the model
        y_train : array-like
            Training data (for RMSSE calculation)
        
        Returns:
        --------
        dict : Dictionary of metrics
        """
        metrics = {
            'Model': model_name,
            'MAE': RegressionMetrics.mae(y_true, y_pred),
            'RMSE': RegressionMetrics.rmse(y_true, y_pred),
            'MSE': RegressionMetrics.mse(y_true, y_pred),
            'R²': RegressionMetrics.r2(y_true, y_pred),
        }
        
        # Calculate MAPE if all values are non-zero
        try:
            metrics['MAPE'] = RegressionMetrics.mape(y_true, y_pred)
        except:
            metrics['MAPE'] = np.nan
        
        # Calculate RMSSE if training data provided
        if y_train is not None:
            try:
                metrics['RMSSE'] = RegressionMetrics.rmsse(y_true, y_pred, y_train)
            except:
                metrics['RMSSE'] = np.nan
        
        return metrics
    
    @staticmethod
    def compare_models(results_dict):
        """
        Compare multiple models
        
        Parameters:
        -----------
        results_dict : dict
            Dictionary with model names as keys and metric dictionaries as values
        
        Returns:
        --------
        pandas.DataFrame : Comparison table
        """
        comparison_df = pd.DataFrame(results_dict).T
        return comparison_df.sort_values('RMSE')
    
    @staticmethod
    def get_best_model(results_dict, metric='RMSE'):
        """
        Identify best performing model
        
        Parameters:
        -----------
        results_dict : dict
            Dictionary of model results
        metric : str
            Metric to evaluate (default: RMSE - lower is better)
        
        Returns:
        --------
        str : Name of best model
        """
        best_model = None
        best_value = float('inf')
        
        for model_name, metrics in results_dict.items():
            if metric in metrics and metrics[metric] < best_value:
                best_value = metrics[metric]
                best_model = model_name
        
        return best_model, best_value
    
    @staticmethod
    def calculate_confidence_interval(y_true, y_pred, confidence=0.95):
        """
        Calculate prediction confidence interval
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        confidence : float
            Confidence level (default: 0.95)
        
        Returns:
        --------
        tuple : (lower_bound, upper_bound)
        """
        residuals = RegressionMetrics.calculate_residuals(y_true, y_pred)
        std_residuals = RegressionMetrics.std_residual(residuals)
        
        # Approximate Z-score for 95% confidence
        z_score = 1.96 if confidence == 0.95 else 2.576
        
        margin_of_error = z_score * std_residuals
        
        lower_bound = y_pred - margin_of_error
        upper_bound = y_pred + margin_of_error
        
        return lower_bound, upper_bound


class ForecastAccuracy:
    """Specific accuracy measures for forecasting"""
    
    @staticmethod
    def directional_accuracy(y_true, y_pred):
        """
        Calculate directional accuracy (% of correct direction predictions)
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        
        Returns:
        --------
        float : Directional accuracy percentage
        """
        if len(y_true) < 2:
            return 0
        
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        
        correct = np.sum(true_direction == pred_direction)
        return (correct / len(true_direction)) * 100
    
    @staticmethod
    def mean_absolute_percentage_error_v2(y_true, y_pred):
        """Alternative MAPE calculation"""
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100 if np.all(y_true != 0) else np.nan
    
    @staticmethod
    def symmetric_mean_absolute_percentage_error(y_true, y_pred):
        """SMAPE - symmetric version"""
        numerator = 2 * np.abs(y_true - y_pred)
        denominator = np.abs(y_true) + np.abs(y_pred)
        return np.mean(numerator / denominator) * 100
    
    @staticmethod
    def theil_u_statistic(y_true, y_pred):
        """
        Theil's U statistic for forecast evaluation
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        
        Returns:
        --------
        float : Theil's U value
        """
        numerator = np.sqrt(np.mean((y_true - y_pred) ** 2))
        denominator = np.sqrt(np.mean(y_true ** 2))
        
        return numerator / denominator if denominator != 0 else 0


def generate_evaluation_report(y_true, y_pred, y_train=None, model_name='Model'):
    """
    Generate comprehensive evaluation report
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    y_train : array-like
        Training data (optional)
    model_name : str
        Model name
    
    Returns:
    --------
    str : Formatted evaluation report
    """
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_model(y_true, y_pred, model_name, y_train)
    
    report = f"\n{'='*50}\n"
    report += f"EVALUATION REPORT: {model_name}\n"
    report += f"{'='*50}\n"
    
    for metric, value in metrics.items():
        if metric != 'Model':
            report += f"{metric:.<20} {value:>15.6f}\n"
    
    # Additional metrics
    dir_acc = ForecastAccuracy.directional_accuracy(y_true, y_pred)
    smape = ForecastAccuracy.symmetric_mean_absolute_percentage_error(y_true, y_pred)
    
    report += f"\n{'Additional Metrics':-^50}\n"
    report += f"{'Directional Accuracy':<20} {dir_acc:>15.2f}%\n"
    report += f"{'SMAPE':<20} {smape:>15.2f}%\n"
    
    report += f"\n{'='*50}\n"
    
    return report
