import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from src.features import add_time_features

class EVForecaster:
    def __init__(self):
        self.model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=1000, learning_rate=0.05)
        self.state_encoder = LabelEncoder()
        self.category_encoder = LabelEncoder()
        self.feature_cols = ['State_Encoded', 'Category_Encoded', 'Month', 'Year', 'Sin_Month', 'Cos_Month', 'Lag_1', 'Rolling_Mean_3']
        
    def train(self, df: pd.DataFrame):
        """
        Trains the XGBoost model.
        """
        df = df.copy()
        
        # Encode Categoricals
        df['State_Encoded'] = self.state_encoder.fit_transform(df['State'])
        df['Category_Encoded'] = self.category_encoder.fit_transform(df['Vehicle_Category'])
        
        # Ensure features exist (assuming add_time_features and add_lag_features called before or here)
        # Let's assume they are present or we call them? 
        # The pipeline script usually calls feature engineering. 
        # But to be safe, let's check.
        if 'Lag_1' not in df.columns:
            raise ValueError("Features missing. Please run feature engineering first.")
            
        X = df[self.feature_cols]
        y = df['Sales']
        
        self.model.fit(X, y)
        print("Model trained successfully.")
        
    def predict(self, df_history: pd.DataFrame, periods: int = 6) -> pd.DataFrame:
        """
        Generates recursive forecasts for all groups in df_history.
        """
        future_predictions = []
        
        # Get unique groups
        groups = df_history.groupby(['State', 'Vehicle_Category'])
        
        for (state, category), group in groups:
            # Sort by date
            group = group.sort_values('Date').copy()
            
            # Get encoded values
            try:
                state_enc = self.state_encoder.transform([state])[0]
                cat_enc = self.category_encoder.transform([category])[0]
            except:
                # New state or category not seen in training
                continue
            
            # Recursive prediction
            current_history = group.copy()
            
            for _ in range(periods):
                last_date = current_history['Date'].iloc[-1]
                next_date = last_date + pd.DateOffset(months=1)
                
                # Create next row features
                next_row = pd.DataFrame({'Date': [next_date]})
                next_row = add_time_features(next_row)
                next_row['State'] = state
                next_row['Vehicle_Category'] = category
                next_row['State_Encoded'] = state_enc
                next_row['Category_Encoded'] = cat_enc
                
                # Calculate Lags
                # Lag_1
                next_row['Lag_1'] = current_history['Sales'].iloc[-1]
                
                # Rolling_Mean_3
                # Get last 2 records + current lag (which is last record) -> last 3 records
                last_3_sales = current_history['Sales'].tail(3)
                next_row['Rolling_Mean_3'] = last_3_sales.mean()
                
                # Predict
                X_next = next_row[self.feature_cols]
                pred_sales = self.model.predict(X_next)[0]
                
                # Ensure non-negative sales
                pred_sales = max(0, pred_sales)
                
                next_row['Sales'] = pred_sales
                next_row['Type'] = 'Forecast'
                
                # Append to history for next iteration
                current_history = pd.concat([current_history, next_row], ignore_index=True)
                
                # Save prediction
                future_predictions.append(next_row)
                
        if not future_predictions:
            return pd.DataFrame()
            
        return pd.concat(future_predictions, ignore_index=True)
