"""
Generate Sample Dataset
Creates synthetic time-series data for demonstration and testing
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

def generate_sample_data(n_samples=200, trend=True, seasonality=True, noise=True):
    """
    Generate synthetic time-series data
    
    Parameters:
    -----------
    n_samples : int
        Number of samples
    trend : bool
        Include trend component
    seasonality : bool
        Include seasonal component
    noise : bool
        Add random noise
    
    Returns:
    --------
    pandas.DataFrame : Generated time-series data
    """
    
    # Time index
    dates = [datetime(2020, 1, 1) + timedelta(days=x) for x in range(n_samples)]
    
    # Base component (mean)
    base = 100
    
    # Trend component (linear increase)
    trend_component = np.arange(n_samples) * (0.5 if trend else 0)
    
    # Seasonality component (annual cycle with daily data)
    seasonality_component = np.zeros(n_samples)
    if seasonality:
        seasonality_component = 30 * np.sin(np.arange(n_samples) * 2 * np.pi / 365)
    
    # Weekly pattern
    weekly_pattern = 10 * np.sin(np.arange(n_samples) * 2 * np.pi / 7)
    
    # Noise
    noise_component = np.zeros(n_samples)
    if noise:
        noise_component = np.random.normal(0, 5, n_samples)
    
    # Combine components
    values = base + trend_component + seasonality_component + weekly_pattern + noise_component
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Value': values,
        'Trend': base + trend_component,
        'Seasonal': seasonality_component
    })
    
    return df


def generate_multivariate_data(n_samples=200):
    """
    Generate multivariate time-series data
    
    Parameters:
    -----------
    n_samples : int
        Number of samples
    
    Returns:
    --------
    pandas.DataFrame : Multivariate time-series data
    """
    
    dates = [datetime(2020, 1, 1) + timedelta(days=x) for x in range(n_samples)]
    
    # Primary variable
    primary = 100 + np.arange(n_samples) * 0.3 + 30 * np.sin(np.arange(n_samples) * 2 * np.pi / 365) + np.random.normal(0, 5, n_samples)
    
    # Related variables
    related1 = primary * 0.8 + np.random.normal(0, 3, n_samples)
    related2 = primary * 0.5 + np.arange(n_samples) * 0.1 + np.random.normal(0, 2, n_samples)
    related3 = 50 + 20 * np.sin(np.arange(n_samples) * 2 * np.pi / 30) + np.random.normal(0, 4, n_samples)
    
    df = pd.DataFrame({
        'Date': dates,
        'Target': primary,
        'Feature1': related1,
        'Feature2': related2,
        'Feature3': related3
    })
    
    return df


def save_sample_data(output_dir='data'):
    """
    Generate and save sample datasets
    
    Parameters:
    -----------
    output_dir : str
        Output directory
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate univariate data
    print("Generating univariate time-series data...")
    univariate_df = generate_sample_data(n_samples=200)
    univariate_path = os.path.join(output_dir, 'univariate_timeseries.csv')
    univariate_df.to_csv(univariate_path, index=False)
    print(f"Saved: {univariate_path}")
    
    # Generate multivariate data
    print("Generating multivariate time-series data...")
    multivariate_df = generate_multivariate_data(n_samples=200)
    multivariate_path = os.path.join(output_dir, 'multivariate_timeseries.csv')
    multivariate_df.to_csv(multivariate_path, index=False)
    print(f"Saved: {multivariate_path}")
    
    print("\nData generation complete!")
    print(f"\nUnivariate data shape: {univariate_df.shape}")
    print(univariate_df.head())
    print(f"\nMultivariate data shape: {multivariate_df.shape}")
    print(multivariate_df.head())


if __name__ == '__main__':
    save_sample_data()
