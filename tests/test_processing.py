import pandas as pd
import pytest
import sys
import os

# Add src to path for import if running directly or via pytest without install
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.processing import standardize_and_aggregate

def test_aggregation_logic():
    # Create dummy DataFrame
    data = {
        'Date': ['2023-01-01', '2023-01-01'],
        'State': ['Delhi', 'Delhi'],
        'Vehicle_Class': ['Scooter', 'Bike'],
        'Sales': [10, 20]
    }
    df = pd.DataFrame(data)
    
    # Run standardization and aggregation
    result_df = standardize_and_aggregate(df)
    
    # Assertions
    # Check if only one row remains for this group
    assert len(result_df) == 1
    
    # Check if category is mapped correctly
    assert result_df.iloc[0]['Vehicle_Category'] == '2-Wheelers'
    
    # Check if sales are summed correctly
    assert result_df.iloc[0]['Sales'] == 30
    
    # Check columns
    expected_columns = ['Date', 'State', 'Vehicle_Category', 'Sales']
    assert list(result_df.columns) == expected_columns

def test_aggregation_logic_mixed_categories():
    # Create dummy DataFrame with mixed categories
    data = {
        'Date': ['2023-01-01', '2023-01-01', '2023-01-01'],
        'State': ['Delhi', 'Delhi', 'Delhi'],
        'Vehicle_Class': ['Scooter', 'Motor Car', 'Bike'],
        'Sales': [10, 50, 20]
    }
    df = pd.DataFrame(data)
    
    # Run standardization and aggregation
    result_df = standardize_and_aggregate(df)
    
    # Should have 2 rows: one for 2-Wheelers (30), one for 4-Wheelers (50)
    assert len(result_df) == 2
    
    two_wheelers = result_df[result_df['Vehicle_Category'] == '2-Wheelers']
    four_wheelers = result_df[result_df['Vehicle_Category'] == '4-Wheelers']
    
    assert two_wheelers['Sales'].iloc[0] == 30
    assert four_wheelers['Sales'].iloc[0] == 50

def test_aggregation_pre_standardized_input():
    # Test with inputs that are already close to standard (like from the CSV)
    data = {
        'Date': ['2023-01-01'],
        'State': ['Delhi'],
        'Vehicle_Class': ['2-Wheelers'],
        'Sales': [100]
    }
    df = pd.DataFrame(data)
    result_df = standardize_and_aggregate(df)
    
    assert result_df.iloc[0]['Vehicle_Category'] == '2-Wheelers'
    assert result_df.iloc[0]['Sales'] == 100
