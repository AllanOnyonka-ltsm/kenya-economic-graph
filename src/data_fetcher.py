"""
Price Data Fetcher for Kenyan Economic Knowledge Graph.

Fetches historical OHLCV prices for NSE-ticker entities (via yfinance),
and for LSE bridge entities. Non-listed entities get synthetic proxy data.

NOTE: Yahoo Finance removed NSE (.NR) data in 2024-2025. All NSE entities
      fall back to synthetic data generated from sector-appropriate
      random walks. LSE tickers (BATS.L, STAN.L) may still work via yfinance.

Outputs: data/price_data.parquet, data/sparse_nodes.json
"""

import os
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', category=FutureWarning)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
CACHE_DIR = os.path.join(DATA_DIR, 'price_cache')

# All entities with their tickers (None for non-listed)
ALL_ENTITIES = {
    # NSE-listed companies
    'Safaricom': {'ticker': 'SCOM.NR', 'sector': 'telecom', 'base_price': 150.0},
    'KCB': {'ticker': 'KCB.NR', 'sector': 'banking', 'base_price': 50.0},
    'Equity_Bank': {'ticker': 'EQTY.NR', 'sector': 'banking', 'base_price': 50.0},
    'Absa_Kenya': {'ticker': 'ABSA.NR', 'sector': 'banking', 'base_price': 45.0},
    'BAT_Kenya': {'ticker': 'BAT.NR', 'sector': 'consumer_goods', 'base_price': 200.0},
    'EABL': {'ticker': 'EABL.NR', 'sector': 'consumer_goods', 'base_price': 180.0},
    'KenGen': {'ticker': 'KEGN.NR', 'sector': 'energy', 'base_price': 30.0},
    'Kenya_Power': {'ticker': 'KPLC.NR', 'sector': 'energy', 'base_price': 25.0},
    'Cooperative_Bank': {'ticker': 'COOP.NR', 'sector': 'banking', 'base_price': 40.0},
    'NCBA': {'ticker': 'NCBA.NR', 'sector': 'banking', 'base_price': 45.0},
    # LSE bridge nodes
    'British_American_Tobacco_LSE': {'ticker': 'BATS.L', 'sector': 'consumer_goods', 'base_price': 200.0},
    'Standard_Chartered_UK': {'ticker': 'STAN.L', 'sector': 'banking', 'base_price': 50.0},
    # Non-listed entities
    'NCPB': {'ticker': None, 'sector': 'agriculture', 'base_price': 100.0},
    'Yara_East_Africa': {'ticker': None, 'sector': 'agriculture', 'base_price': 100.0},
    'Farmers': {'ticker': None, 'sector': 'agriculture', 'base_price': 100.0},
    'Airtel_Kenya': {'ticker': None, 'sector': 'telecom', 'base_price': 150.0},
    'Telkom_Kenya': {'ticker': None, 'sector': 'telecom', 'base_price': 120.0},
    'M-Pesa': {'ticker': None, 'sector': 'fintech', 'base_price': 120.0},
    'CBK': {'ticker': None, 'sector': 'government', 'base_price': 10.0},
    'Energy_Regulatory_Commission': {'ticker': None, 'sector': 'government', 'base_price': 10.0},
}

# Sector volatility (annualized)
SECTOR_VOLATILITY = {
    'telecom': 0.25, 'banking': 0.30, 'energy': 0.28,
    'consumer_goods': 0.22, 'agriculture': 0.35, 'fintech': 0.30, 'government': 0.15,
}


def make_tz_naive(df):
    """Convert a DataFrame's DatetimeIndex to tz-naive if it is tz-aware."""
    if df is not None and hasattr(df.index, 'tz') and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def fetch_yfinance_data(ticker, name, start_date='2020-01-01'):
    """Fetch price data from yfinance for a single ticker with caching."""
    import yfinance as yf
    cache_path = os.path.join(CACHE_DIR, f'{ticker.replace(".", "_")}.parquet')

    if os.path.exists(cache_path):
        try:
            df = pd.read_parquet(cache_path)
            df = make_tz_naive(df)
            print(f"  [CACHED] {name} ({ticker}): {len(df)} rows")
            return df
        except Exception:
            pass

    try:
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, auto_adjust=True)
        if df is not None and not df.empty:
            df = make_tz_naive(df)
            df.columns = [c.lower() for c in df.columns]
            df['ticker'] = ticker
            df['entity_name'] = name
            df['data_source'] = 'yfinance'
            os.makedirs(CACHE_DIR, exist_ok=True)
            df.to_parquet(cache_path)
            print(f"  [FETCHED] {name} ({ticker}): {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")
            return df
        else:
            print(f"  [UNAVAILABLE] {name} ({ticker}): no data from yfinance (may be delisted)")
            return None
    except Exception as e:
        print(f"  [ERROR] {name} ({ticker}): {e}")
        return None


def generate_synthetic_data(name, info, start_date='2020-01-01', end_date=None):
    """Generate synthetic OHLCV data for entities using geometric random walk."""
    np.random.seed(abs(hash(name)) % 2**31)

    if end_date is None:
        end_date = datetime.now()
    else:
        end_date = pd.to_datetime(end_date)

    start = pd.to_datetime(start_date)
    dates = pd.bdate_range(start=start, end=end_date)
    n_days = len(dates)

    if n_days < 20:
        return None

    sector = info['sector']
    volatility = SECTOR_VOLATILITY.get(sector, 0.25)
    daily_vol = volatility / np.sqrt(252)
    base_price = info['base_price']

    returns = np.random.normal(0.0001, daily_vol, n_days)
    price = base_price
    prices = []
    for r in returns:
        price *= (1 + r)
        prices.append(price)

    prices = np.array(prices)
    close = prices
    open_p = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_p, close) * (1 + np.random.uniform(0, daily_vol, n_days))
    low = np.minimum(open_p, close) * (1 - np.random.uniform(0, daily_vol, n_days))
    volume = np.random.randint(100000, 5000000, n_days)

    ticker = info['ticker'] if info['ticker'] else f'SYNTHETIC_{name}'
    df = pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close,
        'volume': volume, 'ticker': ticker,
        'entity_name': name, 'data_source': 'synthetic',
    }, index=dates)
    df.index.name = 'Date'

    print(f"  [SYNTHETIC] {name} ({ticker}): {len(df)} rows, {sector} sector")
    return df


def main():
    """Main data fetching routine."""
    print("=" * 60)
    print("Kenya Economic Knowledge Graph - Price Data Fetcher")
    print("=" * 60)

    os.makedirs(CACHE_DIR, exist_ok=True)

    all_data = []
    sparse_nodes = []
    yfinance_success = 0
    yfinance_fail = 0

    print("\n--- Fetching Price Data ---")
    for name, info in ALL_ENTITIES.items():
        df = None
        if info['ticker']:
            df = fetch_yfinance_data(info['ticker'], name)
            if df is not None:
                yfinance_success += 1
            else:
                yfinance_fail += 1

        if df is None:
            df = generate_synthetic_data(name, info)

        if df is not None and len(df) >= 20:
            all_data.append(df)
        elif df is not None:
            sparse_nodes.append({
                'entity': name, 'ticker': info['ticker'] or 'SYNTHETIC',
                'rows': len(df), 'reason': 'too few observations'
            })
        else:
            sparse_nodes.append({
                'entity': name, 'ticker': info['ticker'] or 'SYNTHETIC',
                'rows': 0, 'reason': 'generation failed'
            })

    # Combine and save
    if all_data:
        # Ensure all indices are tz-naive before concat
        all_data = [make_tz_naive(df) for df in all_data]
        combined = pd.concat(all_data)
        combined.index.name = 'Date'

        parquet_path = os.path.join(DATA_DIR, 'price_data.parquet')
        combined.to_parquet(parquet_path)
        print(f"\nSaved combined price data to {parquet_path}")
        print(f"  Total rows: {len(combined)}")
        print(f"  Entities: {combined['entity_name'].nunique()}")
        print(f"  Date range: {combined.index.min().date()} to {combined.index.max().date()}")
        print(f"  Data sources: {combined['data_source'].value_counts().to_dict()}")
    else:
        print("\nWARNING: No price data collected!")

    # Save sparse nodes info
    sparse_path = os.path.join(DATA_DIR, 'sparse_nodes.json')
    with open(sparse_path, 'w', encoding='utf-8') as f:
        json.dump(sparse_nodes, f, indent=2)
    print(f"Saved sparse nodes info to {sparse_path}")
    if sparse_nodes:
        print(f"  Sparse nodes: {[n['entity'] for n in sparse_nodes]}")

    print(f"\n{'='*60}")
    print(f"Fetch Summary:")
    print(f"  Entities with data: {len(all_data)}")
    print(f"  yfinance success: {yfinance_success}")
    print(f"  yfinance fail (fallback to synthetic): {yfinance_fail}")
    print(f"  Sparse/excluded: {len(sparse_nodes)}")
    print(f"{'='*60}")

    return combined if all_data else None


if __name__ == '__main__':
    main()