# src/feature_engineer.py

import pandas as pd
import os
import ta  # pip install ta

def add_features(input_file, save_path="data/processed/"):
    os.makedirs(save_path, exist_ok=True)

    # Load cleaned data with Date as index
    df = pd.read_csv(input_file, index_col=0)  # no parse_dates here
    df.index = pd.to_datetime(df.index)  # convert index to datetime

    print(f"Loaded cleaned data: {df.shape[0]} rows")

    # Ensure sorted by date
    df.sort_index(inplace=True)

    # === Technical Indicators ===
    df["RSI"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()

    macd = ta.trend.MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"] = macd.macd_diff()

    df["SMA_20"] = ta.trend.SMAIndicator(df["Close"], window=20).sma_indicator()
    df["SMA_50"] = ta.trend.SMAIndicator(df["Close"], window=50).sma_indicator()

    bb = ta.volatility.BollingerBands(df["Close"], window=20, window_dev=2)
    df["BB_High"] = bb.bollinger_hband()
    df["BB_Low"] = bb.bollinger_lband()

    # Lag features
    df["Close_Lag1"] = df["Close"].shift(1)
    df["Close_Lag2"] = df["Close"].shift(2)
    df["Close_Lag3"] = df["Close"].shift(3)

    # Rolling return
    df["Return_3d"] = df["Close"].pct_change(periods=3)

    # Target variable
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # Remove NaN rows caused by indicators/lags
    df.dropna(inplace=True)

    # Save processed dataset with features
    file_name = os.path.basename(input_file).replace("_cleaned.csv", "_features.csv")
    file_path = os.path.join(save_path, file_name)
    df.to_csv(file_path)

    print(f"Feature dataset saved to: {file_path}")
    return df

if __name__ == "__main__":
    cleaned_file = "data/processed/AAPL_2023-08-01_2025-08-11_cleaned.csv"
    df_features = add_features(cleaned_file)
    print(df_features.head())
