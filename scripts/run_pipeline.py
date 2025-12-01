import pandas as pd
import os
import sys
import shutil

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ingestion import load_vahan_data, load_daily_csv_data
from src.processing import standardize_and_aggregate
from src.features import add_time_features, add_lag_features
from src.modeling import EVForecaster

DATA_RAW_DIR = os.path.join('data', 'raw')
DATA_PROCESSED_DIR = os.path.join('data', 'processed')
MASTER_FILE = os.path.join(DATA_PROCESSED_DIR, 'master.csv')
ARCHIVE_DIR = os.path.join(DATA_RAW_DIR, 'archive')

def run():
    print("Starting Pipeline...")
    
    # Ensure archive dir exists
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    
    # 1. Load Master
    if os.path.exists(MASTER_FILE):
        print(f"Loading master data from {MASTER_FILE}")
        master_df = pd.read_csv(MASTER_FILE)
        master_df['Date'] = pd.to_datetime(master_df['Date'])
    else:
        print("No master file found. Creating new.")
        master_df = pd.DataFrame(columns=['Date', 'State', 'Vehicle_Category', 'Sales'])

    # 2. Load New Data
    print(f"Scanning {DATA_RAW_DIR} for new files...")
    
    # A. Load Vahan Excel Files
    raw_excel_df = load_vahan_data(DATA_RAW_DIR)
    
    # B. Load Daily CSV Files
    raw_csv_df = pd.DataFrame()
    csv_files = [f for f in os.listdir(DATA_RAW_DIR) if f.endswith('.csv')]
    for csv_file in csv_files:
        csv_path = os.path.join(DATA_RAW_DIR, csv_file)
        df_csv = load_daily_csv_data(csv_path)
        raw_csv_df = pd.concat([raw_csv_df, df_csv], ignore_index=True)
        
    # Combine Raw Data
    raw_df = pd.concat([raw_excel_df, raw_csv_df], ignore_index=True)
    
    if raw_df.empty:
        print("No new data found.")
        # Even if no new data, we might want to re-train or just exit?
        # Let's exit if no new data and master exists.
        if not master_df.empty:
             # We can still run training/forecasting if needed, but for this script (ingestion pipeline), maybe just exit.
             # But wait, maybe we want to re-generate features/forecasts?
             # The prompt says "Append new data... Save back".
             # Let's proceed only if we have data (new or old).
             pass
    else:
        print(f"Loaded {len(raw_df)} raw rows.")
        
        # 3. Process New Data
        print("Standardizing and Aggregating new data...")
        processed_new_df = standardize_and_aggregate(raw_df)
        
        # 4. Append to Master
        print("Appending to master...")
        # Ensure columns match
        processed_new_df = processed_new_df[master_df.columns]
        master_df = pd.concat([master_df, processed_new_df], ignore_index=True)
        
        # Move processed files to archive
        # We need to know which files were processed. load_vahan_data doesn't return file list.
        # But we can just move all .xlsx and .csv files in raw to archive now.
        for filename in os.listdir(DATA_RAW_DIR):
            if filename.endswith('.xlsx') or filename.endswith('.csv'):
                src_path = os.path.join(DATA_RAW_DIR, filename)
                dst_path = os.path.join(ARCHIVE_DIR, filename)
                shutil.move(src_path, dst_path)
                print(f"Archived {filename}")

    if master_df.empty:
        print("Master DataFrame is empty. Exiting.")
        return

    # 5. Final Safety Check (Aggregation)
    print("Performing final safety aggregation...")
    # GroupBy Date, State, Category and Sum Sales
    master_df = master_df.groupby(['Date', 'State', 'Vehicle_Category'])['Sales'].sum().reset_index()
    
    # 6. Feature Engineering (for Master)
    # We save the raw aggregated master, but for modeling we need features.
    # Usually we save the "clean" data (Date, State, Category, Sales) as master.
    # And generate features on the fly or save a separate "features.csv".
    # The prompt says "Save back to data/processed/master.csv".
    # I'll save the clean aggregated data.
    
    print(f"Saving master data with {len(master_df)} rows to {MASTER_FILE}")
    master_df.to_csv(MASTER_FILE, index=False)
    
    # Optional: Train and Forecast here?
    # The prompt says "scripts/run_pipeline.py ... Logic: Load... Process... Append... Save".
    # It doesn't explicitly say "Train and Forecast".
    # But "Objective: ... train a time-series model, and visualize predictions."
    # Maybe the dashboard handles training or there's a separate script?
    # Or I should add it here.
    # "Phase 3: Execution Script ... Logic: ... Save back to data/processed/master.csv."
    # It seems this script is for ETL.
    # But I'll add a "training" step or just leave it for the dashboard or a separate call.
    # Given "run_pipeline.py" usually implies end-to-end, I'll add a model training and saving step if I had a model artifact path.
    # But the prompt didn't ask to save the model.
    # I'll stick to the prompt's explicit logic for this file.
    
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    run()
