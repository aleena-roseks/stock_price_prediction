# src/data_fetcher.py

import yfinance as yf
import pandas as pd
import os
from datetime import datetime

def fetch_stock_data(ticker, start_date, end_date, save_path="data/raw/"):
    # Create directory if it doesn't exist
    os.makedirs(save_path, exist_ok=True)
    
    # Download historical data
    print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
    data = yf.download(ticker, start=start_date, end=end_date)
    
    # Save as CSV
    file_name = f"{ticker}_{start_date}_{end_date}.csv"
    file_path = os.path.join(save_path, file_name)
    data.to_csv(file_path)
    
    print(f"Data saved to: {file_path}")
    return data

if __name__ == "__main__":
    # Example: Fetch 2 years of Apple stock data
    today = datetime.today().strftime('%Y-%m-%d')
    start = "2023-08-01"
    end = today
    
    df = fetch_stock_data("AAPL", start, end)
    print(df.head())
