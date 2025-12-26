
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def calculate_sma(df, period=20):
    """Calculate Simple Moving Average manually"""
    return df['Close'].rolling(window=period).mean()

def calculate_rsi(df, period=14):
    """Calculate RSI manually using Wilder's smoothing"""
    # Calculate price changes
    delta = df['Close'].diff()
    
    # Separate gains and losses
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    # Calculate average gain and loss using Wilder's smoothing
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    
    # For subsequent periods, use Wilder's smoothing
    for i in range(period, len(df)):
        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period-1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period-1) + loss.iloc[i]) / period
    
    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

def calculate_macd(df, fast=12, slow=26, signal=9):
    """Calculate MACD manually"""
    # Calculate EMAs
    ema_fast = df['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=slow, adjust=False).mean()
    
    # MACD line
    macd_line = ema_fast - ema_slow
    
    # Signal line
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    
    # Histogram
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


def calculate_bollinger_bands(df, period=20, std_dev=2):
    """Calculate Bollinger Bands manually"""
    # Middle band (SMA)
    middle_band = df['Close'].rolling(window=period).mean()
    
    # Standard deviation
    std = df['Close'].rolling(window=period).std()
    
    # Upper and lower bands
    upper_band = middle_band + (std * std_dev)
    lower_band = middle_band - (std * std_dev)
    
    return upper_band, middle_band, lower_band

def calculate_volume_metrics(df, period=20):
    """Calculate volume metrics"""
    avg_volume = df['Volume'].rolling(window=period).mean()
    volume_ratio = df['Volume'] / avg_volume
    return avg_volume, volume_ratio

def calculate_adx(df, period=14):
    """Calculate ADX manually"""
    # True Range
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    # Directional Movement
    high_diff = df['High'] - df['High'].shift()
    low_diff = df['Low'].shift() - df['Low']
    
    plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0).flatten()
    minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0).flatten()
    
    # Convert to Series
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)
    
    # Smooth with Wilder's method
    tr_smooth = tr.rolling(window=period).mean()
    plus_dm_smooth = plus_dm.rolling(window=period).mean()
    minus_dm_smooth = minus_dm.rolling(window=period).mean()
    
    # Directional Indicators
    plus_di = 100 * (plus_dm_smooth / tr_smooth)
    minus_di = 100 * (minus_dm_smooth / tr_smooth)
    
    # DX
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    
    # ADX
    adx = dx.rolling(window=period).mean()
    
    return adx, plus_di, minus_di

def calculate_atr(df, period=14):
    """Calculate ATR manually"""
    # True Range
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    # ATR using Wilder's smoothing
    atr = tr.rolling(window=period).mean()
    
    return atr

def calculate_vwap(df):
    """Calculate VWAP manually"""
    # Typical Price
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    
    # Cumulative (Price * Volume) and Cumulative Volume
    cumulative_pv = (typical_price * df['Volume']).cumsum()
    cumulative_volume = df['Volume'].cumsum()
    
    # VWAP
    vwap = cumulative_pv / cumulative_volume
    
    return vwap

def add_all_indicators(df):
    """
    Add all technical indicators to the dataframe
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with OHLCV data (Open, High, Low, Close, Volume)
    
    Returns:
    --------
    df : pandas.DataFrame
        DataFrame with all technical indicators added as new columns
    """
    
    print("Calculating indicators...")
    
    # 1. Simple Moving Averages
    print("  - Calculating SMAs...")
    df['SMA_20'] = calculate_sma(df, period=20)
    df['SMA_50'] = calculate_sma(df, period=50)
    df['SMA_200'] = calculate_sma(df, period=200)
    
    # 2. RSI
    print("  - Calculating RSI...")
    df['RSI_14'] = calculate_rsi(df, period=14)
    
    # 3. MACD
    print("  - Calculating MACD...")
    df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df, fast=12, slow=26, signal=9)
    
    # 4. Bollinger Bands
    print("  - Calculating Bollinger Bands...")
    df['BB_Upper'], df['BB_Middle'], df['BB_Lower'] = calculate_bollinger_bands(df, period=20, std_dev=2)
    
    # 5. Volume Metrics
    print("  - Calculating Volume metrics...")
    df['Avg_Volume_20'], df['Volume_Ratio'] = calculate_volume_metrics(df, period=20)
    
    # 6. ADX
    print("  - Calculating ADX...")
    df['ADX'], df['Plus_DI'], df['Minus_DI'] = calculate_adx(df, period=14)
    
    # 7. ATR
    print("  - Calculating ATR...")
    df['ATR_14'] = calculate_atr(df, period=14)
    
    # 8. VWAP
    print("  - Calculating VWAP...")
    df['VWAP'] = calculate_vwap(df)
    
    print("✓ All indicators calculated successfully!")
    
    return df


def get_stock_with_indicators(ticker, period='5y'):
    """
    Download stock data and add all technical indicators
    
    Parameters:
    -----------
    ticker : str
        Stock ticker symbol (e.g., 'RELIANCE.NS')
    period : str
        Time period for historical data (e.g., '1y', '5y', '10y')
    
    Returns:
    --------
    df : pandas.DataFrame
        DataFrame with OHLCV data and all technical indicators
    """
    
    print(f"Downloading data for {ticker}...")
    df = yf.download(ticker, period=period, progress=False)
    
    # Fix MultiIndex columns if they exist
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    if df.empty:
        print(f"❌ No data found for {ticker}")
        return None
    
    print(f"✓ Downloaded {len(df)} rows")
    
    # Add all indicators
    df = add_all_indicators(df)
    
    return df


def get_multiple_stocks_with_indicators(tickers, period='5y',save =False, save_folder='stock_data'):
    """
    Download multiple stocks and add all technical indicators
    
    Parameters:
    -----------
    tickers : list
        List of stock ticker symbols
    period : str
        Time period for historical data
    save_folder : str
        Folder to save CSV files (optional)
    
    Returns:
    --------
    stock_data : dict
        Dictionary with ticker as key and DataFrame as value
    """
    
    stock_data = {}
    
    # Create folder if saving
    if save:
        os.makedirs(save_folder, exist_ok=True)
    
    for i, ticker in enumerate(tickers, 1):
        print(f"\n[{i}/{len(tickers)}] Processing {ticker}...")
        
        df = get_stock_with_indicators(ticker, period)
        
        if df is not None:
            stock_data[ticker] = df
            
            # Save to CSV if folder specified
            if save:
                filename = f"{save_folder}/{ticker.replace('.NS', '')}_indicators.csv"
                df.to_csv(filename)
                print(f"  ✓ Saved to {filename}")
        
        print("-" * 50)
    
    print(f"\n✓✓✓ Successfully processed {len(stock_data)}/{len(tickers)} stocks")
    
    return stock_data
