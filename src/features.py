import pandas as pd
import numpy as np

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds time-based features: Month, Year, Sin_Month, Cos_Month.
    """
    df = df.copy()
    
    # Ensure Date is datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    df['Month'] = df['Date'].dt.month
    df['Year'] = df['Date'].dt.year
    
    # Cyclic features for Month
    df['Sin_Month'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Cos_Month'] = np.cos(2 * np.pi * df['Month'] / 12)
    
    return df

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds lag features: Lag_1 (previous month sales) and Rolling_Mean_3.
    Assumes data is monthly.
    """
    df = df.copy()
    
    # Ensure Date is datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by State, Category, Date
    df = df.sort_values(by=['State', 'Vehicle_Category', 'Date'])
    
    # Group by State and Category
    grouped = df.groupby(['State', 'Vehicle_Category'])
    
    # Add Lag_1
    df['Lag_1'] = grouped['Sales'].shift(1)
    
    # Add Rolling_Mean_3 (window=3, min_periods=1)
    # Note: rolling includes current row by default, so we should shift first if we want strictly past data for prediction?
    # Usually for forecasting at time T, we use data up to T-1.
    # If we use rolling on the shifted data, it's safe.
    # Or we can use rolling on current data but shift the result.
    # Let's use shift(1) then rolling(3).
    
    df['Rolling_Mean_3'] = grouped['Sales'].shift(1).rolling(window=3, min_periods=1).mean()
    
    # Fill NaNs if necessary, or leave them for the model to handle (XGBoost handles NaNs)
    # But usually for the first month, Lag_1 is NaN.
    # We might fill with 0 or drop initial rows.
    # For now, let's fill with 0 for simplicity, or keep NaNs.
    # XGBoost handles NaNs, but let's fill with 0 to be safe for other models if swapped.
    df['Lag_1'] = df['Lag_1'].fillna(0)
    df['Rolling_Mean_3'] = df['Rolling_Mean_3'].fillna(0)
    
    return df
