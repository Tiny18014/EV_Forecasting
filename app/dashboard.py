import streamlit as st
import pandas as pd
import plotly.express as px
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.features import add_time_features, add_lag_features
from src.modeling import EVForecaster

DATA_PROCESSED_DIR = os.path.join('data', 'processed')
MASTER_FILE = os.path.join(DATA_PROCESSED_DIR, 'master.csv')

st.set_page_config(page_title="EV Demand Forecasting", layout="wide")

st.title("⚡ EV Demand Forecasting System")

@st.cache_data
def load_data():
    if not os.path.exists(MASTER_FILE):
        return pd.DataFrame()
    df = pd.read_csv(MASTER_FILE)
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

if df.empty:
    st.warning("No data found. Please run the pipeline to ingest data.")
else:
    # Sidebar Filters
    st.sidebar.header("Filters")
    states = ['All'] + sorted(df['State'].unique().tolist())
    selected_state = st.sidebar.selectbox("Select State", states)
    
    categories = ['All'] + sorted(df['Vehicle_Category'].unique().tolist())
    selected_category = st.sidebar.selectbox("Select Category", categories)
    
    # Filter Data
    filtered_df = df.copy()
    if selected_state != 'All':
        filtered_df = filtered_df[filtered_df['State'] == selected_state]
    if selected_category != 'All':
        filtered_df = filtered_df[filtered_df['Vehicle_Category'] == selected_category]
        
    # Historical Plot
    st.subheader("Historical Sales")
    fig = px.line(filtered_df, x='Date', y='Sales', color='Vehicle_Category', line_group='State', title="Historical Sales Trends")
    st.plotly_chart(fig, use_container_width=True)
    
    # Forecasting Section
    st.subheader("Demand Forecasting")
    
    periods = st.slider("Forecast Periods (Months)", min_value=1, max_value=24, value=6)
    
    if st.button("Train Model & Forecast"):
        with st.spinner("Training Model..."):
            # Prepare Data
            # We need to add features to the WHOLE dataset for training
            # But we should probably train on the filtered view? 
            # No, train on ALL data to capture patterns, then predict for specific.
            # Or train on all data.
            
            train_df = df.copy()
            train_df = add_time_features(train_df)
            train_df = add_lag_features(train_df)
            
            # Drop NaNs created by lags
            train_df = train_df.dropna()
            
            forecaster = EVForecaster()
            forecaster.train(train_df)
            
            st.success("Model Trained!")
            
        with st.spinner("Generating Forecasts..."):
            # Predict
            # We pass the original df (with history) to predict
            # predict method handles feature generation for future
            
            # We need to pass the dataframe with 'Sales' populated (history)
            # The predict method expects a dataframe with history to generate lags.
            # It uses the last rows of this dataframe.
            
            # Let's pass the full dataframe (with time features added? No, predict adds them for future, but needs history)
            # My predict implementation takes `df_history` and uses it to seed the recursion.
            # It expects `Date`, `State`, `Vehicle_Category`, `Sales`.
            
            forecast_df = forecaster.predict(df, periods=periods)
            
            if not forecast_df.empty:
                # Filter forecast for display
                display_forecast = forecast_df.copy()
                if selected_state != 'All':
                    display_forecast = display_forecast[display_forecast['State'] == selected_state]
                if selected_category != 'All':
                    display_forecast = display_forecast[display_forecast['Vehicle_Category'] == selected_category]
                
                # Combine history and forecast for plotting
                # Add 'Type' column
                history_plot = filtered_df.copy()
                history_plot['Type'] = 'History'
                
                display_forecast['Type'] = 'Forecast'
                
                combined_plot = pd.concat([history_plot, display_forecast], ignore_index=True)
                
                fig_forecast = px.line(combined_plot, x='Date', y='Sales', color='Type', line_dash='Type', 
                                     facet_col='Vehicle_Category' if selected_category == 'All' else None,
                                     title="Sales Forecast")
                st.plotly_chart(fig_forecast, use_container_width=True)
                
                st.dataframe(display_forecast)
            else:
                st.error("Could not generate forecasts.")
