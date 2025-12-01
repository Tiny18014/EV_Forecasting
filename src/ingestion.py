import pandas as pd
import os
import re
from glob import glob

def extract_state_from_text(text):
    # List of Indian states/UTs (simplified for example)
    states = [
        "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", 
        "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", 
        "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", 
        "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", 
        "Uttarakhand", "West Bengal", "Delhi", "Chandigarh", "Ladakh", "Jammu and Kashmir",
        "Puducherry", "Andaman and Nicobar Islands", "Dadra and Nagar Haveli and Daman and Diu",
        "Lakshadweep"
    ]
    text_upper = text.upper()
    for state in states:
        if state.upper() in text_upper:
            return state
    return None

def extract_date_from_filename(filename):
    # Try to find patterns like YYYY-MM, MMM-YYYY, etc.
    # Example: Jan_2023, 2023-01
    
    # Match YYYY-MM
    match = re.search(r'(\d{4})-(\d{2})', filename)
    if match:
        return f"{match.group(1)}-{match.group(2)}-01"
    
    # Match MonthName_YYYY or MonthName-YYYY
    # This is a bit harder without a full library, but let's try basic
    months = {
        'JAN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04', 'MAY': '05', 'JUN': '06',
        'JUL': '07', 'AUG': '08', 'SEP': '09', 'OCT': '10', 'NOV': '11', 'DEC': '12'
    }
    
    filename_upper = filename.upper()
    for month_name, month_num in months.items():
        # Look for Month followed by Year (4 digits)
        match = re.search(rf'{month_name}.*?(\d{{4}})', filename_upper)
        if match:
            return f"{match.group(1)}-{month_num}-01"
            
    return None

def load_vahan_data(directory_path):
    """
    Scans a folder for .xlsx files and loads them into a raw DataFrame.
    Handles Vahan portal quirks.
    
    Args:
        directory_path (str): Path to the directory containing raw Excel files.
        
    Returns:
        pd.DataFrame: Raw DataFrame with columns ['Date', 'State', 'Vehicle_Class', 'Sales']
    """
    all_files = glob(os.path.join(directory_path, "*.xlsx"))
    
    if not all_files:
        print(f"No .xlsx files found in {directory_path}")
        return pd.DataFrame(columns=['Date', 'State', 'Vehicle_Class', 'Sales'])
    
    df_list = []
    
    for file_path in all_files:
        filename = os.path.basename(file_path)
        print(f"Processing file: {filename}")
        
        try:
            # Read the file. Vahan files often have metadata in first few rows.
            # We'll try to read with header=0 first, if it looks wrong, we might search for header.
            # But often Vahan exports are clean tables or have a few lines of header.
            # Let's try to read the whole file and find the header row.
            
            # Read first few rows to check for metadata
            df_preview = pd.read_excel(file_path, header=None, nrows=10)
            
            # Try to find the header row containing "Vehicle Class" or similar
            header_row_idx = -1
            for idx, row in df_preview.iterrows():
                row_str = row.astype(str).str.upper().tolist()
                if any("VEHICLE CLASS" in s for s in row_str) or any("VEHICLE CATEGORY" in s for s in row_str):
                    header_row_idx = idx
                    break
            
            if header_row_idx == -1:
                # Fallback: assume header is row 0
                header_row_idx = 0
                
            # Read actual data
            df = pd.read_excel(file_path, header=header_row_idx)
            
            # Normalize columns
            df.columns = [str(c).strip() for c in df.columns]
            
            # Identify columns
            vehicle_col = next((c for c in df.columns if "VEHICLE CLASS" in c.upper() or "VEHICLE CATEGORY" in c.upper()), None)
            sales_col = next((c for c in df.columns if "TOTAL" in c.upper() or "SALES" in c.upper() or "ELECTRIC" in c.upper()), None)
            
            # If we can't find sales col, maybe it's the last column? Or specific to EV?
            # Let's assume there's a column "Total" or "Electric(BOV)"
            if not sales_col:
                # Fallback: look for numeric columns
                numeric_cols = df.select_dtypes(include=['number']).columns
                if len(numeric_cols) > 0:
                    sales_col = numeric_cols[-1] # Assume last numeric column is sales
            
            if not vehicle_col or not sales_col:
                print(f"Skipping {filename}: Could not identify Vehicle Class or Sales columns.")
                continue
                
            # Extract State
            state = extract_state_from_text(filename)
            if not state:
                # Try extracting from header rows (from df_preview)
                for idx, row in df_preview.iterrows():
                    row_str = " ".join(row.astype(str).tolist())
                    state = extract_state_from_text(row_str)
                    if state:
                        break
            
            if not state:
                state = "Unknown" # Or raise error
                
            # Extract Date
            date = extract_date_from_filename(filename)
            if not date:
                # Try to find a date column?
                # Or default to today? No, that's bad for history.
                # Let's assume if not found, we might need manual intervention or it's in the file content.
                # For now, default to a placeholder or skip.
                # Let's try to find a date in the header rows too.
                for idx, row in df_preview.iterrows():
                    row_str = " ".join(row.astype(str).tolist())
                    # Look for patterns like "Month: Jan 2023"
                    # This is complex, let's stick to filename for now as per prompt hint "Extract the State name from the header or filename"
                    pass
                
                if not date:
                    print(f"Warning: Could not extract date from {filename}. Using file modification date or skipping.")
                    # Fallback to file mod time? No, that's unreliable.
                    # Let's just set it to None and filter later or error out.
                    date = pd.NaT
            
            # Prepare subset
            subset = df[[vehicle_col, sales_col]].copy()
            subset.columns = ['Vehicle_Class', 'Sales']
            subset['State'] = state
            subset['Date'] = date
            
            # Clean Sales column (remove commas, handle NaNs)
            subset['Sales'] = pd.to_numeric(subset['Sales'].astype(str).str.replace(',', ''), errors='coerce').fillna(0)
            
            # Filter out total rows or garbage
            subset = subset[subset['Vehicle_Class'].notna()]
            subset = subset[~subset['Vehicle_Class'].astype(str).str.upper().str.contains('TOTAL')]
            
            df_list.append(subset)
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            
    if not df_list:
        return pd.DataFrame(columns=['Date', 'State', 'Vehicle_Class', 'Sales'])
        
    final_df = pd.concat(df_list, ignore_index=True)
    
    # Reorder columns
    final_df = final_df[['Date', 'State', 'Vehicle_Class', 'Sales']]
    
    return final_df

def load_daily_csv_data(file_path):
    """
    Loads the historical daily CSV file and prepares it for the pipeline.
    Converts daily data to monthly format (Month Start).
    
    Args:
        file_path (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: DataFrame with columns ['Date', 'State', 'Vehicle_Class', 'Sales']
                      where Date is normalized to the first of the month.
    """
    print(f"Processing historical CSV: {file_path}")
    try:
        df = pd.read_csv(file_path)
        
        # Rename columns to match pipeline expectations
        # CSV: Date, State, Vehicle_Category, EV_Sales_Quantity
        # Target: Date, State, Vehicle_Class, Sales
        
        rename_map = {
            'Vehicle_Category': 'Vehicle_Class',
            'EV_Sales_Quantity': 'Sales'
        }
        df = df.rename(columns=rename_map)
        
        # Ensure required columns exist
        required_cols = ['Date', 'State', 'Vehicle_Class', 'Sales']
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV missing required columns. Found: {df.columns}")
            return pd.DataFrame()
            
        # Convert Date to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Normalize Date to Month Start (This is crucial for mixing daily and monthly data)
        # We want 2021-01-15 to become 2021-01-01
        df['Date'] = df['Date'].dt.to_period('M').dt.to_timestamp()
        
        return df[required_cols]
        
    except Exception as e:
        print(f"Error reading CSV {file_path}: {e}")
        return pd.DataFrame()
