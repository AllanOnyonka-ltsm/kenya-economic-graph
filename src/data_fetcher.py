"""
Price Data Fetcher for Kenyan Economic Knowledge Graph.

Data sources, tried in order:
  yfinance, the afx.kwayisi.org historical scraper, then Stooq CSV.
  Synthetic data is generated when all of them fail; it is for demonstration
  only and is excluded from evaluation.

Also fetches Kenya macro indicators from the World Bank API.

Outputs: data/price_data.parquet, data/sparse_nodes.json, data/macro_data.json
"""

import os
import io
import json
import sys
import time
import warnings
import zlib
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

warnings.filterwarnings('ignore', category=FutureWarning)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
CACHE_DIR = os.path.join(DATA_DIR, 'price_cache')
CACHE_MAX_AGE_SECONDS = 86400
# Fixed so that demonstration series do not change length from day to day.
SYNTHETIC_END_DATE = '2024-12-31'

# ── Entity definitions ─────────────────────────────────────────────────────
# ticker_yf: yfinance ticker (None if not available)
# ticker_nse: NSE symbol for afx.kwayisi.org scraping
# ticker_stooq: Stooq ticker for CSV fallback
ALL_ENTITIES = {
    # NSE-listed companies
    'Safaricom': {
        'ticker_yf': 'SCOM.NR', 'ticker_nse': 'SCOM',
        'ticker_stooq': None, 'sector': 'telecom', 'base_price': 25.0,
    },
    'KCB': {
        'ticker_yf': 'KCB.NR', 'ticker_nse': 'KCB',
        'ticker_stooq': None, 'sector': 'banking', 'base_price': 40.0,
    },
    'Equity_Bank': {
        'ticker_yf': 'EQTY.NR', 'ticker_nse': 'EQTY',
        'ticker_stooq': None, 'sector': 'banking', 'base_price': 45.0,
    },
    'Absa_Kenya': {
        'ticker_yf': 'ABSA.NR', 'ticker_nse': 'ABSA',
        'ticker_stooq': None, 'sector': 'banking', 'base_price': 13.0,
    },
    'BAT_Kenya': {
        'ticker_yf': 'BAT.NR', 'ticker_nse': 'BAT',
        'ticker_stooq': None, 'sector': 'consumer_goods', 'base_price': 300.0,
    },
    'EABL': {
        'ticker_yf': 'EABL.NR', 'ticker_nse': 'EABL',
        'ticker_stooq': None, 'sector': 'consumer_goods', 'base_price': 150.0,
    },
    'KenGen': {
        'ticker_yf': 'KEGN.NR', 'ticker_nse': 'KEGN',
        'ticker_stooq': None, 'sector': 'energy', 'base_price': 5.0,
    },
    'Kenya_Power': {
        'ticker_yf': 'KPLC.NR', 'ticker_nse': 'KPLC',
        'ticker_stooq': None, 'sector': 'energy', 'base_price': 2.0,
    },
    'Cooperative_Bank': {
        'ticker_yf': 'COOP.NR', 'ticker_nse': 'COOP',
        'ticker_stooq': None, 'sector': 'banking', 'base_price': 14.0,
    },
    'NCBA': {
        'ticker_yf': 'NCBA.NR', 'ticker_nse': 'NCBA',
        'ticker_stooq': None, 'sector': 'banking', 'base_price': 40.0,
    },
    # LSE bridge nodes — yfinance WORKS for these
    'British_American_Tobacco_LSE': {
        'ticker_yf': 'BATS.L', 'ticker_nse': None,
        'ticker_stooq': 'BATS.UK', 'sector': 'consumer_goods', 'base_price': 2500.0,
    },
    'Standard_Chartered_UK': {
        'ticker_yf': 'STAN.L', 'ticker_nse': None,
        'ticker_stooq': 'STAN.UK', 'sector': 'banking', 'base_price': 800.0,
    },
    # Additional LSE bridge nodes for richer cross-market signal
    'Diageo_LSE': {
        'ticker_yf': 'DGE.L', 'ticker_nse': None,
        'ticker_stooq': 'DGE.UK', 'sector': 'consumer_goods', 'base_price': 2700.0,
    },
    'Vodafone_LSE': {
        'ticker_yf': 'VOD.L', 'ticker_nse': None,
        'ticker_stooq': 'VOD.UK', 'sector': 'telecom', 'base_price': 70.0,
    },
    # Non-listed entities (synthetic only)
    'NCPB': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'agriculture', 'base_price': 100.0,
    },
    'Yara_East_Africa': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'agriculture', 'base_price': 100.0,
    },
    'Farmers': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'agriculture', 'base_price': 100.0,
    },
    'Airtel_Kenya': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'telecom', 'base_price': 150.0,
    },
    'Telkom_Kenya': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'telecom', 'base_price': 120.0,
    },
    'M-Pesa': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'fintech', 'base_price': 120.0,
    },
    'CBK': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'government', 'base_price': 10.0,
    },
    'Energy_Regulatory_Commission': {
        'ticker_yf': None, 'ticker_nse': None,
        'ticker_stooq': None, 'sector': 'government', 'base_price': 10.0,
    },
}

# Sector volatility (annualized) — used for synthetic fallback
SECTOR_VOLATILITY = {
    'telecom': 0.25, 'banking': 0.30, 'energy': 0.28,
    'consumer_goods': 0.22, 'agriculture': 0.35, 'fintech': 0.30,
    'government': 0.15,
}


# ── Tier 1: yfinance ───────────────────────────────────────────────────────

def make_tz_naive(df):
    """Convert a DataFrame's DatetimeIndex to tz-naive if it is tz-aware."""
    if df is not None and hasattr(df.index, 'tz') and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


def read_fresh_cache(path):
    """Return the cached frame if it exists and is recent, else None."""
    if not os.path.exists(path):
        return None
    try:
        if time.time() - os.path.getmtime(path) >= CACHE_MAX_AGE_SECONDS:
            return None
        return pd.read_parquet(path)
    except (OSError, ValueError, ImportError) as e:
        print(f"  [CACHE ERROR] {path}: {type(e).__name__}: {e}")
        return None


def fetch_yfinance_data(ticker, name, start_date='2020-01-01'):
    """Fetch price data from yfinance for a single ticker with caching."""
    import yfinance as yf
    cache_path = os.path.join(CACHE_DIR, f'{ticker.replace(".", "_")}.parquet')

    df = read_fresh_cache(cache_path)
    if df is not None:
        print(f"  [CACHED] {name} ({ticker}): {len(df)} rows")
        return make_tz_naive(df)

    try:
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, auto_adjust=True)
        if df is not None and not df.empty and len(df) >= 20:
            df = make_tz_naive(df)
            df.columns = [c.lower() for c in df.columns]
            df['ticker'] = ticker
            df['entity_name'] = name
            df['data_source'] = 'yfinance'
            os.makedirs(CACHE_DIR, exist_ok=True)
            df.to_parquet(cache_path)
            print(f"  [YFINANCE] {name} ({ticker}): {len(df)} rows, "
                  f"{df.index[0].date()} to {df.index[-1].date()}")
            return df
        else:
            print(f"  [YFINANCE EMPTY] {name} ({ticker}): no data returned")
            return None
    except Exception as e:
        print(f"  [YFINANCE ERROR] {name} ({ticker}): {e}")
        return None


def scrape_nse_historical(nse_symbol, name, start_date='2020-01-01'):
    """Try to get historical NSE data from afx.kwayisi.org.

    Returns DataFrame or None. Historical data is limited on free scrapers
    so we mainly get current/recent prices and fill gaps with other sources.
    """
    cache_path = os.path.join(
        CACHE_DIR, f'nse_hist_{nse_symbol}.parquet'
    )

    df = read_fresh_cache(cache_path)
    if df is not None:
        print(f"  [NSE HIST CACHED] {name} ({nse_symbol}): {len(df)} rows")
        return df.loc[start_date:]

    # afx.kwayisi.org has per-stock historical pages
    url = f"https://afx.kwayisi.org/nse/{nse_symbol.lower()}/"
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                          'AppleWebKit/537.36'
        }
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return None

        soup = BeautifulSoup(resp.text, 'html.parser')
        tables = soup.find_all('table')

        for table in tables:
            rows = table.find_all('tr')
            if len(rows) < 5:
                continue

            records = []
            for row in rows[1:]:  # skip header
                cells = row.find_all('td')
                if len(cells) >= 5:
                    try:
                        date_str = cells[0].get_text(strip=True)
                        close = float(
                            cells[1].get_text(strip=True).replace(',', '')
                        )
                        # Some pages have Open/High/Low/Volume
                        high = close
                        low = close
                        open_p = close
                        volume = 0
                        if len(cells) >= 6:
                            open_p = float(
                                cells[2].get_text(strip=True).replace(',', '')
                            ) or close
                            high = float(
                                cells[3].get_text(strip=True).replace(',', '')
                            ) or close
                            low = float(
                                cells[4].get_text(strip=True).replace(',', '')
                            ) or close
                            vol_text = cells[5].get_text(strip=True)\
                                .replace(',', '')
                            volume = int(vol_text) if vol_text else 0

                        records.append({
                            'date': date_str,
                            'open': open_p, 'high': high,
                            'low': low, 'close': close,
                            'volume': volume,
                        })
                    except (ValueError, IndexError):
                        continue

            if records:
                df = pd.DataFrame(records)
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
                df = df.dropna(subset=['date'])
                df = df.set_index('date').sort_index()
                df['ticker'] = nse_symbol
                df['entity_name'] = name
                df['data_source'] = 'afx_kwayisi_scrape'

                os.makedirs(CACHE_DIR, exist_ok=True)
                df.to_parquet(cache_path)
                print(f"  [NSE HIST] {name} ({nse_symbol}): "
                      f"{len(df)} rows scraped")
                return df.loc[start_date:]

        return None

    except Exception as e:
        print(f"  [NSE HIST ERROR] {name} ({nse_symbol}): {e}")
        return None


# ── Tier 3: Stooq CSV fallback ──────────────────────────────────────────────

def fetch_stooq_data(ticker, name, start_date='2020-01-01'):
    """Fetch historical data from Stooq as CSV download.

    Stooq provides free historical data for many global tickers including LSE.
    """
    cache_path = os.path.join(CACHE_DIR, f'stooq_{ticker.replace(".", "_")}.parquet')

    df = read_fresh_cache(cache_path)
    if df is not None:
        print(f"  [STOOQ CACHED] {name} ({ticker}): {len(df)} rows")
        return df

    start_fmt = start_date.replace('-', '')
    end_fmt = datetime.now().strftime('%Y%m%d')
    url = (f"https://stooq.com/q/d/l/"
           f"?s={ticker}&d1={start_fmt}&d2={end_fmt}&i=d")

    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                          'AppleWebKit/537.36'
        }
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        # Stooq returns CSV
        df = pd.read_csv(io.StringIO(resp.text))
        if df.empty or 'Date' not in df.columns:
            print(f"  [STOOQ EMPTY] {name} ({ticker}): no data")
            return None

        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date').sort_index()
        df.columns = [c.lower() for c in df.columns]
        df['ticker'] = ticker
        df['entity_name'] = name
        df['data_source'] = 'stooq'

        if len(df) >= 20:
            os.makedirs(CACHE_DIR, exist_ok=True)
            df.to_parquet(cache_path)
            print(f"  [STOOQ] {name} ({ticker}): {len(df)} rows, "
                  f"{df.index[0].date()} to {df.index[-1].date()}")
            return df
        else:
            print(f"  [STOOQ SPARSE] {name} ({ticker}): only {len(df)} rows")
            return None

    except Exception as e:
        print(f"  [STOOQ ERROR] {name} ({ticker}): {e}")
        return None


# ── Synthetic fallback ──────────────────────────────────────────────────────

def generate_synthetic_data(name, info, start_date='2020-01-01', end_date=SYNTHETIC_END_DATE):
    """Generate synthetic OHLCV data as last resort fallback."""
    rng = np.random.default_rng(zlib.crc32(name.encode('utf-8')))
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

    returns = rng.normal(0.0001, daily_vol, n_days)
    price = base_price
    prices = []
    for r in returns:
        price *= (1 + r)
        prices.append(price)

    prices = np.array(prices)
    close = prices
    open_p = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_p, close) * (
        1 + rng.uniform(0, daily_vol, n_days)
    )
    low = np.minimum(open_p, close) * (
        1 - rng.uniform(0, daily_vol, n_days)
    )
    volume = rng.integers(100000, 5000000, n_days)

    ticker_label = info.get('ticker_nse') or info.get('ticker_yf') or \
        f'SYNTHETIC_{name}'
    df = pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close,
        'volume': volume, 'ticker': ticker_label,
        'entity_name': name, 'data_source': 'synthetic',
    }, index=dates)
    df.index.name = 'Date'

    print(f"  [SYNTHETIC DEMO] {name} ({ticker_label}): "
          f"{len(df)} rows, {sector} sector")
    return df


# ── World Bank API ──────────────────────────────────────────────────────────

def fetch_worldbank_kenya_data():
    """Fetch Kenya macro indicators from World Bank API (free, no key needed).

    Returns dict with GDP growth, inflation, unemployment, etc.
    """
    indicators = {
        'NY.GDP.MKTP.KD.ZG': 'gdp_growth_pct',
        'FP.CPI.TOTL.ZG': 'inflation_pct',
        'SL.UEM.TOTL.ZS': 'unemployment_pct',
        'GC.DOD.TOTL.GD.ZS': 'debt_to_gdp_pct',
        'BN.CAB.XOKA.GD.ZS': 'current_account_gdp_pct',
    }

    results = {}
    for indicator_code, label in indicators.items():
        url = (f"https://api.worldbank.org/v2/country/KE/indicator/"
               f"{indicator_code}?format=json&per_page=20&date=2015:2026")
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if len(data) > 1 and data[1]:
                series = []
                for entry in data[1]:
                    if entry['value'] is not None:
                        series.append({
                            'year': int(entry['date']),
                            'value': float(entry['value']),
                        })
                results[label] = sorted(series, key=lambda x: x['year'])
                print(f"  [WORLDBANK] {label}: {len(series)} data points")
            else:
                print(f"  [WORLDBANK EMPTY] {label}: no data")
        except (requests.RequestException, ValueError, KeyError) as e:
            print(f"  [WORLDBANK ERROR] {label}: {e}")

    failed = [label for label in indicators.values() if label not in results]
    return results, failed


# ── Main orchestrator ───────────────────────────────────────────────────────

def _is_usable(df):
    """Check if a DataFrame has enough data to be useful."""
    return df is not None and not df.empty and len(df) >= 20


def fetch_entity_data(name, info, start_date='2020-01-01'):
    """Fetch data for a single entity.

    Returns (frame, sparse_record). sparse_record is None when real data was found.
    """
    sources = (
        ('yfinance', info.get('ticker_yf'), fetch_yfinance_data),
        ('afx_kwayisi_scrape', info.get('ticker_nse'), scrape_nse_historical),
        ('stooq', info.get('ticker_stooq'), fetch_stooq_data),
    )
    tried = []
    for source, ticker, fetch in sources:
        if not ticker:
            continue
        df = fetch(ticker, name, start_date)
        if _is_usable(df):
            return df, None
        tried.append({'source': source, 'rows': 0 if df is None else len(df)})

    record = {
        'entity': name,
        'reason': 'no source returned at least 20 rows',
        'sources_tried': tried,
    }
    return generate_synthetic_data(name, info, start_date), record


def main():
    """Main data fetching routine."""
    print("=" * 60)
    print("Kenya Economic Knowledge Graph - Price Data Fetcher")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Strategy: yfinance -> NSE scraper -> Stooq -> synthetic demonstration data")

    os.makedirs(CACHE_DIR, exist_ok=True)

    all_data = []
    sparse_nodes = []
    source_counts = {}

    print("\n--- Fetching Price Data ---")
    for name, info in ALL_ENTITIES.items():
        df, sparse_record = fetch_entity_data(name, info)

        if sparse_record:
            sparse_nodes.append(sparse_record)
        if df is not None:
            all_data.append(df)
            src = df['data_source'].iloc[0]
            source_counts[src] = source_counts.get(src, 0) + 1

    print("\n--- Fetching Kenya Macro Data (World Bank) ---")
    macro_data, failed_indicators = fetch_worldbank_kenya_data()
    macro_path = os.path.join(DATA_DIR, 'macro_data.json')
    if failed_indicators:
        print(f"ERROR: Keeping existing {macro_path}; failed indicators: {failed_indicators}")
    else:
        with open(macro_path, 'w', encoding='utf-8') as f:
            json.dump(macro_data, f, indent=2)
        print(f"Saved macro data to {macro_path}")

    # Combine and save price data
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
        print(f"  Date range: {combined.index.min().date()} "
              f"to {combined.index.max().date()}")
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
    for src, cnt in sorted(source_counts.items()):
        print(f"  {src}: {cnt} entities")
    print(f"  Without real data: {len(sparse_nodes)}")
    print(f"{'='*60}")

    if failed_indicators:
        sys.exit(1)
    return combined if all_data else None


if __name__ == '__main__':
    main()