import pandas as pd

def map_vehicle_category(category):
    """
    Maps raw vehicle categories to standard buckets.
    """
    if not isinstance(category, str):
        return 'Others'
    
    cat_upper = category.upper().strip()
    
    # 2-Wheelers
    if any(x in cat_upper for x in ['TWO WHEELER', 'M-CYCLE', 'SCOOTER', 'MOPED', 'MOTOR CYCLE', 'BIKE', '2-WHEELER']):
        return '2-Wheelers'
    
    # 3-Wheelers
    if any(x in cat_upper for x in ['THREE WHEELER', 'E-RICKSHAW', 'E-CART', 'AUTO RICKSHAW', '3-WHEELER']):
        return '3-Wheelers'
    
    # 4-Wheelers (Cars, LMV)
    if any(x in cat_upper for x in ['MOTOR CAR', 'LMV', 'LIGHT MOTOR VEHICLE', 'JEEP', 'VAN', 'OMNI BUS', '4-WHEELER', 'CAR']):
        return '4-Wheelers'
        
    # Bus
    if 'BUS' in cat_upper and 'OMNI' not in cat_upper: # OMNI BUS is usually a van/car type in some contexts, but let's be careful. Vahan usually classifies BUS separately.
        return 'Bus'
    
    # Goods Vehicles (often 4-wheelers or larger, but let's put them in Others or 4-Wheelers depending on specific requirement. 
    # For now, if it's a truck/lorry, maybe 'Others' or a new category. 
    # The prompt asks for: ['2-Wheelers', '3-Wheelers', '4-Wheelers', 'Bus', 'Others']
    
    return 'Others'

def standardize_and_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes vehicle categories and aggregates sales by Date, State, and Category.
    
    Args:
        df (pd.DataFrame): Raw DataFrame with columns ['Date', 'State', 'Vehicle_Class', 'Sales']
        
    Returns:
        pd.DataFrame: Aggregated DataFrame with columns ['Date', 'State', 'Vehicle_Category', 'Sales']
    """
    # Ensure copy to avoid SettingWithCopyWarning
    df = df.copy()
    
    # Step A: Standardize
    # Map 'Vehicle_Class' to 'Vehicle_Category'
    df['Vehicle_Category'] = df['Vehicle_Class'].apply(map_vehicle_category)
    
    # Step B: Aggregate
    # GroupBy(['Date', 'State', 'Vehicle_Category'])['Sales'].sum()
    # We reset_index to get a flat DataFrame back
    aggregated_df = df.groupby(['Date', 'State', 'Vehicle_Category'])['Sales'].sum().reset_index()
    
    return aggregated_df
