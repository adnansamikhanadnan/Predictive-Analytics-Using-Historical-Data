"""
Main Prediction Pipeline
End-to-end workflow: data loading, preprocessing, model training, evaluation, and visualization
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import load_and_preprocess, DataPreprocessor
from src.model_training import RegressionModels, TimeSeriesModels, ModelPredictor, train_multiple_models
from src.evaluation_metrics import ModelEvaluator, generate_evaluation_report
from src.visualization import TrendVisualizer
from src.generate_sample_data import save_sample_data
from src.historical_forecasting import (
    create_lagged_regression_dataset,
    load_builtin_historical_dataset,
    recursive_regression_forecast,
    split_lagged_dataset,
    train_arima_forecast,
)


def parse_args():
    """Parse command-line arguments for the demo pipeline."""
    parser = argparse.ArgumentParser(description='Predictive analytics forecasting pipeline')
    parser.add_argument('--use-sample-data', action='store_true', help='Use the synthetic multivariate sample data for the regression demo')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test size for sequential splits')
    parser.add_argument('--lag-count', type=int, default=6, help='Number of lag features for historical regression')
    parser.add_argument('--forecast-steps', type=int, default=40, help='Forecast horizon for the ARIMA demo')
    return parser.parse_args()


def main():
    """Main execution pipeline"""
    args = parse_args()
    
    print("=" * 70)
    print("PREDICTIVE ANALYTICS - FORECASTING SYSTEM")
    print("=" * 70)
    
    # Step 1: Generate or load data
    print("\n[1/6] Data Loading...")
    if args.use_sample_data:
        data_file = 'data/multivariate_timeseries.csv'

        if not os.path.exists(data_file):
            print("Sample data not found. Generating...")
            save_sample_data()

        # Load and preprocess data
        df, preprocessor = load_and_preprocess(
            data_file,
            handle_missing='forward_fill',
            remove_outliers_flag=False,
            normalize=False
        )

        print(f"Data loaded: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"\nFirst few rows:\n{df.head()}")
    else:
        data_file = 'statsmodels.sunspots'
        df = load_builtin_historical_dataset('sunspots')
        preprocessor = DataPreprocessor()

        print(f"Data loaded: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"\nFirst few rows:\n{df.head()}")
    
    # Step 2: Prepare data for modeling
    print("\n[2/6] Data Preparation...")
    if args.use_sample_data:
        # Drop date column if present
        if 'Date' in df.columns:
            df = df.drop('Date', axis=1)

        # Select target variable (last column)
        target_col = df.columns[-1]
        print(f"Target variable: {target_col}")

        # Split data (maintaining temporal order for time-series)
        X_train, X_test, y_train, y_test = preprocessor.train_test_split_timeseries(
            df, test_size=args.test_size, target_col=target_col
        )

        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        history_values = y_train
    else:
        target_col = 'Value'
        lagged_df = create_lagged_regression_dataset(df, target_col=target_col, lag_count=args.lag_count)
        train_df, test_df = split_lagged_dataset(lagged_df, test_size=args.test_size)

        feature_columns = [column for column in lagged_df.columns if column.startswith('lag_')]
        X_train = train_df[feature_columns].values
        X_test = test_df[feature_columns].values
        y_train = train_df[target_col].values
        y_test = test_df[target_col].values

        print(f"Target variable: {target_col}")
        print(f"Lag features: {feature_columns}")
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        print(f"Forecast horizon: {len(y_test)}")
        history_values = train_df[target_col].values
    
    # Step 3: Train models
    print("\n[3/6] Model Training...")
    
    models = train_multiple_models(
        X_train, y_train,
        X_test, y_test,
        include_timeseries=False,  # Set to True to include ARIMA/LSTM
        data_for_arima=y_train
    )
    
    print(f"Trained {len(models)} models")
    
    # Step 4: Make predictions
    print("\n[4/6] Generating Predictions...")
    
    predictions = {}
    model_predictor = ModelPredictor()
    
    for model_name, model in models.items():
        if model_name == 'polynomial':
            predictions[model_name] = model_predictor.predict_polynomial(model, X_test)
        elif model_name in ['lstm', 'lstm_history']:
            continue
        else:
            predictions[model_name] = model_predictor.predict_regression(model, X_test)
    
    print(f"Generated predictions for {len(predictions)} models")
    
    # Step 5: Evaluate models
    print("\n[5/6] Model Evaluation...")
    
    evaluator = ModelEvaluator()
    results = {}
    
    for model_name, y_pred in predictions.items():
        metrics = evaluator.evaluate_model(y_test, y_pred, model_name, y_train)
        results[model_name] = metrics
        print(f"\n{model_name.upper()}:")
        print(f"  MAE:  {metrics['MAE']:.6f}")
        print(f"  RMSE: {metrics['RMSE']:.6f}")
        print(f"  R²:   {metrics['R²']:.6f}")
    
    # Compare models
    comparison_df = evaluator.compare_models(results)
    print("\n" + "="*50)
    print("MODEL COMPARISON (sorted by RMSE):")
    print("="*50)
    print(comparison_df)
    
    best_model, best_rmse = evaluator.get_best_model(results, metric='RMSE')
    print(f"\nBest Model: {best_model} (RMSE: {best_rmse:.6f})")
    
    # Step 6: Visualizations
    print("\n[6/6] Creating Visualizations...")
    
    visualizer = TrendVisualizer(output_dir='outputs/plots')
    
    # Get best model predictions for detailed analysis
    best_pred = predictions[best_model]
    
    # Plot comparisons
    visualizer.plot_actual_vs_predicted(
        y_test, best_pred,
        title=f'Actual vs Predicted - {best_model.title()}',
        save_name=f'{best_model}_actual_vs_predicted.png'
    )
    
    visualizer.plot_residuals(
        y_test, best_pred,
        title=f'Residual Analysis - {best_model.title()}',
        save_name=f'{best_model}_residuals.png'
    )
    
    # Confidence intervals
    lower, upper = evaluator.calculate_confidence_interval(y_test, best_pred)
    visualizer.plot_prediction_with_confidence_interval(
        y_test, best_pred, lower, upper,
        title=f'Predictions with 95% Confidence Interval - {best_model.title()}',
        save_name=f'{best_model}_confidence_interval.png'
    )
    
    # Model comparison plot
    visualizer.plot_multiple_models(
        y_test, predictions,
        title='Multi-Model Predictions Comparison',
        save_name='model_comparison.png'
    )
    
    # Metrics comparison
    visualizer.plot_metrics_comparison(
        comparison_df,
        title='Model Performance Metrics',
        save_name='metrics_comparison.png'
    )
    
    # Feature importance (for tree-based models)
    if 'random_forest' in models:
        rf_model = models['random_forest']
        feature_names = [f'Feature_{i}' for i in range(X_test.shape[1])] if args.use_sample_data else [f'Lag_{i}' for i in range(1, X_test.shape[1] + 1)]
        visualizer.plot_feature_importance(
            feature_names,
            rf_model.feature_importances_,
            title='Feature Importance - Random Forest',
            save_name='feature_importance.png'
        )
    
    # Step 7: Save results
    print("\n" + "="*70)
    print("SAVING RESULTS...")
    print("="*70)
    
    os.makedirs('outputs', exist_ok=True)
    
    # Save predictions
    results_df = pd.DataFrame({
        'Actual': y_test,
        **predictions
    })
    results_df.to_csv('outputs/predictions.csv', index=False)
    print("✓ Saved: outputs/predictions.csv")
    
    # Save metrics
    comparison_df.to_csv('outputs/model_metrics.csv')
    print("✓ Saved: outputs/model_metrics.csv")
    
    # Save detailed report
    with open('outputs/evaluation_report.txt', 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("PREDICTIVE ANALYTICS - EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Dataset: {data_file}\n")
        f.write(f"Target Variable: {target_col}\n")
        f.write(f"Mode: {'Synthetic regression demo' if args.use_sample_data else 'Historical lagged regression demo'}\n")
        f.write(f"Training Samples: {len(y_train)}\n")
        f.write(f"Test Samples: {len(y_test)}\n\n")
        
        f.write("="*70 + "\n")
        f.write("MODEL PERFORMANCE\n")
        f.write("="*70 + "\n\n")
        
        for model_name, metrics in sorted(results.items(), 
                                         key=lambda x: x[1]['RMSE']):
            f.write(generate_evaluation_report(
                y_test, predictions[model_name],
                y_train, model_name
            ))
        
        f.write(f"\n{'='*70}\n")
        f.write(f"BEST MODEL: {best_model.upper()}\n")
        f.write(f"RMSE: {best_rmse:.6f}\n")
        f.write(f"{'='*70}\n")
    
    print("✓ Saved: outputs/evaluation_report.txt")
    
    print("\n" + "="*70)
    print("✓ PIPELINE COMPLETE")
    print("="*70)
    print("\nGenerated outputs:")
    print("  - outputs/predictions.csv")
    print("  - outputs/model_metrics.csv")
    print("  - outputs/evaluation_report.txt")
    print("  - outputs/plots/ (visualization files)")
    print("\nNext steps:")
    print("  1. Review outputs/evaluation_report.txt for detailed metrics")
    print("  2. Check outputs/plots/ for visualizations")
    print("  3. Use Jupyter notebook for further exploration")
    print("     jupyter notebook notebooks/exploration.ipynb")

    # Step 8: Historical future forecasting demo
    print("\n[7/7] Historical Forecast Demo...")

    historical_df = load_builtin_historical_dataset("sunspots")
    split_idx = int(len(historical_df) * 0.8)
    train_df = historical_df.iloc[:split_idx].copy()
    test_df = historical_df.iloc[split_idx:].copy()

    forecast_result = train_arima_forecast(
        train_df,
        test_df,
        target_col='Value',
        order=(1, 1, 1),
        forecast_horizon=len(test_df)
    )

    forecast_metrics = evaluator.evaluate_model(
        forecast_result['actual'],
        forecast_result['forecast'],
        model_name='ARIMA Historical Forecast',
        y_train=forecast_result['train_values']
    )

    print("\nHistorical Forecast Metrics:")
    print(f"  MAE:  {forecast_metrics['MAE']:.6f}")
    print(f"  RMSE: {forecast_metrics['RMSE']:.6f}")
    print(f"  R²:   {forecast_metrics['R²']:.6f}")

    forecast_result['results_df'].to_csv('outputs/historical_forecast.csv', index=False)
    print("✓ Saved: outputs/historical_forecast.csv")

    with open('outputs/historical_forecast_report.txt', 'w') as f:
        f.write(generate_evaluation_report(
            forecast_result['actual'],
            forecast_result['forecast'],
            forecast_result['train_values'],
            'ARIMA Historical Forecast'
        ))
    print("✓ Saved: outputs/historical_forecast_report.txt")

    visualizer.plot_forecast_series(
        forecast_result['train_values'],
        forecast_result['actual'],
        forecast_result['forecast'],
        title='Sunspots Historical Forecast with ARIMA',
        save_name='historical_arima_forecast.png'
    )

    forecast_result['results_df'].to_csv('outputs/historical_forecast.csv', index=False)
    print("✓ Saved: outputs/historical_forecast.csv")

    if not args.use_sample_data:
        # Recursive regression forecast on the historical series for a second future-trend baseline
        best_regression_model_name = best_model
        best_regression_model = models[best_regression_model_name]
        recent_window = history_values[-args.lag_count:]

        if best_regression_model_name == 'polynomial':
            recursive_regression = recursive_regression_forecast(
                best_regression_model['model'],
                recent_window,
                steps=len(y_test),
                poly_features=best_regression_model['poly_features']
            )
        else:
            recursive_regression = recursive_regression_forecast(
                best_regression_model,
                recent_window,
                steps=len(y_test)
            )

        historical_regression_metrics = evaluator.evaluate_model(
            y_test,
            recursive_regression,
            model_name=f'{best_regression_model_name.title()} Historical Forecast',
            y_train=y_train
        )

        print("\nRecursive Regression Historical Forecast Metrics:")
        print(f"  MAE:  {historical_regression_metrics['MAE']:.6f}")
        print(f"  RMSE: {historical_regression_metrics['RMSE']:.6f}")
        print(f"  R²:   {historical_regression_metrics['R²']:.6f}")

        visualizer.plot_forecast_series(
            history_values,
            y_test,
            recursive_regression,
            title='Historical Regression Forecast',
            save_name='historical_regression_forecast.png'
        )

    print("Historical forecasting complete.")


if __name__ == '__main__':
    main()
