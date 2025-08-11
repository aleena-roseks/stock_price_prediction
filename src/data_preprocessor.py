# src/data_preprocessor.py

import pandas as pd
import os

def clean_stock_data(input_file, save_path="data/processed/"):
    os.makedirs(save_path, exist_ok=True)
    
    # Read CSV without parse_dates first
    df = pd.read_csv(input_file, header=[0, 1])  # handle multi-level headers
    
    # Flatten multi-level columns like ('Close', 'AAPL') → 'Close'
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    
    # Convert 'Date' from index to datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
    else:
        # In case Date is already index from CSV
        df.index = pd.to_datetime(df.index)
    
    # Sort by date
    df.sort_index(inplace=True)
    
    # Handle missing values
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # Remove duplicates
    df = df[~df.index.duplicated(keep='first')]
    
    # Save cleaned data
    file_name = os.path.basename(input_file).replace(".csv", "_cleaned.csv")
    file_path = os.path.join(save_path, file_name)
    df.to_csv(file_path)
    
    print(f"Cleaned data saved to: {file_path}")
    return df

if __name__ == "__main__":
    raw_file = "data/raw/AAPL_2023-08-01_2025-08-11.csv"
    cleaned_df = clean_stock_data(raw_file)
    print(cleaned_df.head())
