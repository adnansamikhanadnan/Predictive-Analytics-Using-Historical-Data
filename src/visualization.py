"""
Visualization Module
Creates plots and visualizations for predictions and trend analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 10


class TrendVisualizer:
    """Visualization utilities for trend analysis and predictions"""
    
    def __init__(self, output_dir='outputs/plots'):
        """Initialize visualizer with output directory"""
        self.output_dir = output_dir
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
    
    def plot_actual_vs_predicted(self, y_true, y_pred, title='Actual vs Predicted', 
                                 save_name='actual_vs_predicted.png'):
        """
        Plot actual vs predicted values
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        plt.figure(figsize=(14, 6))
        
        x = np.arange(len(y_true))
        plt.plot(x, y_true, 'o-', label='Actual', linewidth=2, markersize=4)
        plt.plot(x, y_pred, 's--', label='Predicted', linewidth=2, markersize=4)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Time Period', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {filepath}")
    
    def plot_residuals(self, y_true, y_pred, title='Residual Analysis', 
                      save_name='residuals.png'):
        """
        Plot residuals for error analysis
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residuals over time
        axes[0, 0].plot(residuals, 'o-', linewidth=1, markersize=4, color='steelblue')
        axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.7)
        axes[0, 0].set_title('Residuals Over Time', fontweight='bold')
        axes[0, 0].set_ylabel('Residual Value')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Histogram of residuals
        axes[0, 1].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0, 1].set_title('Distribution of Residuals', fontweight='bold')
        axes[0, 1].set_xlabel('Residual Value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Actual vs Residuals
        axes[1, 1].scatter(y_pred, residuals, alpha=0.6, s=30, color='steelblue')
        axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.7)
        axes[1, 1].set_title('Predicted vs Residuals', fontweight='bold')
        axes[1, 1].set_xlabel('Predicted Value')
        axes[1, 1].set_ylabel('Residual Value')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
        
        filepath = os.path.join(self.output_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {filepath}")
    
    def plot_prediction_with_confidence_interval(self, y_true, y_pred, lower_bound, 
                                                upper_bound, title='Prediction with Confidence Interval',
                                                save_name='confidence_interval.png'):
        """
        Plot predictions with confidence intervals
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        lower_bound : array-like
            Lower confidence bound
        upper_bound : array-like
            Upper confidence bound
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        plt.figure(figsize=(14, 6))
        
        x = np.arange(len(y_true))
        
        plt.plot(x, y_true, 'o-', label='Actual', linewidth=2, markersize=4, color='darkblue')
        plt.plot(x, y_pred, 's--', label='Predicted', linewidth=2, markersize=4, color='red')
        plt.fill_between(x, lower_bound, upper_bound, alpha=0.2, color='red', label='95% Confidence Interval')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Time Period', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {filepath}")
    
    def plot_multiple_models(self, y_true, predictions_dict, title='Model Comparison',
                            save_name='model_comparison.png'):
        """
        Compare multiple model predictions
        
        Parameters:
        -----------
        y_true : array-like
            True values
        predictions_dict : dict
            Dictionary of model predictions {model_name: predictions}
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        plt.figure(figsize=(16, 7))
        
        x = np.arange(len(y_true))
        plt.plot(x, y_true, 'ko-', label='Actual', linewidth=3, markersize=5)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(predictions_dict)))
        
        for (model_name, predictions), color in zip(predictions_dict.items(), colors):
            plt.plot(x, predictions, '--', label=model_name, linewidth=2, color=color, alpha=0.8)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Time Period', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(fontsize=10, loc='best', ncol=2)
        plt.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {filepath}")
    
    def plot_metrics_comparison(self, metrics_df, title='Model Metrics Comparison',
                               save_name='metrics_comparison.png'):
        """
        Plot comparison of evaluation metrics
        
        Parameters:
        -----------
        metrics_df : pandas.DataFrame
            DataFrame with models as index and metrics as columns
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        # Select numeric columns while skipping the string model label column if present
        numeric_cols = [col for col in metrics_df.columns if col != 'Model']
        metrics_df_numeric = metrics_df[numeric_cols].apply(pd.to_numeric, errors='coerce')
        
        if len(numeric_cols) == 0:
            print(f"Warning: No numeric columns found in metrics DataFrame")
            return
        
        fig, axes = plt.subplots(1, len(numeric_cols), figsize=(15, 5))
        
        if len(numeric_cols) == 1:
            axes = [axes]
        
        for ax, metric in zip(axes, numeric_cols):
            metrics_df_numeric[metric].plot(kind='bar', ax=ax, color='steelblue')
            ax.set_title(metric, fontweight='bold')
            ax.set_ylabel('Value')
            ax.set_xlabel('Model')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        
        filepath = os.path.join(self.output_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {filepath}")

    def plot_forecast_series(self, historical_values, actual_future, forecast_values,
                             title='Historical Data Forecast', save_name='forecast_series.png'):
        """
        Plot historical values together with actual future values and forecasts.

        Parameters:
        -----------
        historical_values : array-like
            Training history values.
        actual_future : array-like
            Held-out actual future values.
        forecast_values : array-like
            Forecasted values for the future horizon.
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        historical_values = np.asarray(historical_values)
        actual_future = np.asarray(actual_future)
        forecast_values = np.asarray(forecast_values)

        plt.figure(figsize=(15, 6))

        history_x = np.arange(len(historical_values))
        future_x = np.arange(len(historical_values), len(historical_values) + len(actual_future))

        plt.plot(history_x, historical_values, label='Historical', color='steelblue', linewidth=2)
        plt.plot(future_x, actual_future, label='Actual Future', color='darkgreen', linewidth=2)
        plt.plot(future_x, forecast_values, label='Forecast', color='crimson', linestyle='--', linewidth=2)
        plt.axvline(x=len(historical_values) - 1, color='gray', linestyle=':', alpha=0.8)

        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Time Period', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(fontsize=10, loc='best')
        plt.grid(True, alpha=0.3)

        filepath = os.path.join(self.output_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Saved: {filepath}")
    
    def plot_time_series_decomposition(self, data, periods=12, title='Time Series Decomposition',
                                      save_name='decomposition.png'):
        """
        Plot trend, seasonality, and residuals
        
        Parameters:
        -----------
        data : array-like
            Time series data
        periods : int
            Seasonal period
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            
            # Convert to pandas Series if needed
            if not isinstance(data, pd.Series):
                data = pd.Series(data)
            
            decomposition = seasonal_decompose(data, model='additive', period=periods)
            
            fig, axes = plt.subplots(4, 1, figsize=(14, 10))
            
            decomposition.observed.plot(ax=axes[0], color='steelblue')
            axes[0].set_ylabel('Observed')
            axes[0].grid(True, alpha=0.3)
            
            decomposition.trend.plot(ax=axes[1], color='green')
            axes[1].set_ylabel('Trend')
            axes[1].grid(True, alpha=0.3)
            
            decomposition.seasonal.plot(ax=axes[2], color='orange')
            axes[2].set_ylabel('Seasonal')
            axes[2].grid(True, alpha=0.3)
            
            decomposition.resid.plot(ax=axes[3], color='red')
            axes[3].set_ylabel('Residual')
            axes[3].grid(True, alpha=0.3)
            
            plt.suptitle(title, fontsize=14, fontweight='bold')
            
            filepath = os.path.join(self.output_dir, save_name)
            plt.tight_layout()
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Saved: {filepath}")
        except ImportError:
            print("statsmodels required for time series decomposition")
    
    def plot_feature_importance(self, feature_names, importance_values, title='Feature Importance',
                               save_name='feature_importance.png'):
        """
        Plot feature importance
        
        Parameters:
        -----------
        feature_names : list
            Feature names
        importance_values : array-like
            Importance values
        title : str
            Plot title
        save_name : str
            Filename for saving
        """
        plt.figure(figsize=(12, 6))
        
        sorted_idx = np.argsort(importance_values)[::-1][:20]  # Top 20
        
        plt.barh(range(len(sorted_idx)), importance_values[sorted_idx], color='steelblue')
        plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
        plt.xlabel('Importance', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')
        
        filepath = os.path.join(self.output_dir, save_name)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved: {filepath}")
