"""
Data Preprocessing Module
Handles data cleaning, normalization, and preparation for model training
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Preprocessing utilities for time-series and regression data"""
    
    def __init__(self, scale_method='minmax'):
        """
        Initialize preprocessor
        
        Parameters:
        -----------
        scale_method : str
            'minmax' for MinMaxScaler or 'standard' for StandardScaler
        """
        if scale_method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()
        self.scale_method = scale_method
        self.original_min = None
        self.original_max = None
    
    def handle_missing_values(self, df, method='forward_fill'):
        """
        Handle missing values in dataframe
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe
        method : str
            'forward_fill', 'backward_fill', 'interpolate', or 'drop'
        
        Returns:
        --------
        pandas.DataFrame : Cleaned dataframe
        """
        df_clean = df.copy()
        
        if method == 'forward_fill':
            df_clean = df_clean.ffill().bfill()
        elif method == 'backward_fill':
            df_clean = df_clean.bfill().ffill()
        elif method == 'interpolate':
            df_clean = df_clean.interpolate(method='linear')
        elif method == 'drop':
            df_clean = df_clean.dropna()
        
        return df_clean
    
    def detect_outliers(self, data, method='iqr', threshold=1.5):
        """
        Detect outliers using IQR or Z-score
        
        Parameters:
        -----------
        data : array-like
            Input data
        method : str
            'iqr' or 'zscore'
        threshold : float
            IQR multiplier (default 1.5) or z-score threshold (default 3)
        
        Returns:
        --------
        numpy.ndarray : Boolean mask of outliers
        """
        if method == 'iqr':
            Q1 = np.percentile(data, 25)
            Q3 = np.percentile(data, 75)
            IQR = Q3 - Q1
            outliers = (data < Q1 - threshold * IQR) | (data > Q3 + threshold * IQR)
        else:  # zscore
            mean = np.mean(data)
            std = np.std(data)
            outliers = np.abs((data - mean) / std) > threshold
        
        return outliers
    
    def remove_outliers(self, df, columns, method='iqr'):
        """
        Remove outliers from specified columns
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe
        columns : list
            Column names to check for outliers
        method : str
            Detection method
        
        Returns:
        --------
        pandas.DataFrame : Dataframe with outliers removed
        """
        df_clean = df.copy()
        
        for col in columns:
            outliers = self.detect_outliers(df_clean[col].values, method=method)
            df_clean = df_clean[~outliers]
        
        return df_clean
    
    def normalize_data(self, data):
        """
        Normalize data using configured scaler
        
        Parameters:
        -----------
        data : array-like or pandas.DataFrame
            Input data to normalize
        
        Returns:
        --------
        numpy.ndarray : Normalized data
        """
        if isinstance(data, pd.DataFrame):
            data_values = data.values
        else:
            data_values = np.array(data).reshape(-1, 1) if len(np.array(data).shape) == 1 else np.array(data)
        
        self.original_min = data_values.min(axis=0)
        self.original_max = data_values.max(axis=0)
        
        return self.scaler.fit_transform(data_values)
    
    def denormalize_data(self, normalized_data):
        """
        Reverse normalization
        
        Parameters:
        -----------
        normalized_data : array-like
            Normalized data
        
        Returns:
        --------
        numpy.ndarray : Original scale data
        """
        return self.scaler.inverse_transform(normalized_data)
    
    def create_sequences(self, data, sequence_length=10):
        """
        Create sequences for LSTM training
        
        Parameters:
        -----------
        data : numpy.ndarray
            Input time-series data
        sequence_length : int
            Length of sequences
        
        Returns:
        --------
        tuple : (X, y) sequences for training
        """
        X, y = [], []
        
        for i in range(len(data) - sequence_length):
            X.append(data[i:i + sequence_length])
            y.append(data[i + sequence_length])
        
        return np.array(X), np.array(y)
    
    def train_test_split_timeseries(self, df, test_size=0.2, target_col=None):
        """
        Split time-series data maintaining temporal order
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Time-series dataframe
        test_size : float
            Proportion of test data
        target_col : str
            Target column name (default: last column)
        
        Returns:
        --------
        tuple : (X_train, X_test, y_train, y_test)
        """
        if target_col is None:
            target_col = df.columns[-1]
        
        split_idx = int(len(df) * (1 - test_size))
        
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        
        X_train = train_df.drop(columns=[target_col]).values
        y_train = train_df[target_col].values
        X_test = test_df.drop(columns=[target_col]).values
        y_test = test_df[target_col].values
        
        return X_train, X_test, y_train, y_test
    
    def feature_scaling(self, X_train, X_test):
        """
        Scale features using training data statistics
        
        Parameters:
        -----------
        X_train : numpy.ndarray
            Training features
        X_test : numpy.ndarray
            Test features
        
        Returns:
        --------
        tuple : (X_train_scaled, X_test_scaled)
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled


def load_and_preprocess(filepath, target_col=None, handle_missing='forward_fill', 
                        remove_outliers_flag=True, normalize=True):
    """
    Complete preprocessing pipeline
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
    target_col : str
        Target column name
    handle_missing : str
        Missing value handling method
    remove_outliers_flag : bool
        Whether to remove outliers
    normalize : bool
        Whether to normalize data
    
    Returns:
    --------
    tuple : (processed_df, preprocessor_object)
    """
    # Load data
    df = pd.read_csv(filepath)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Handle missing values
    df = preprocessor.handle_missing_values(df, method=handle_missing)
    
    # Remove outliers if requested
    if remove_outliers_flag and len(df) > 0:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df = preprocessor.remove_outliers(df, numeric_cols)
    
    return df, preprocessor
