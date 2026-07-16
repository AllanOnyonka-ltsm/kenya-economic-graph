# Kenya Economic Knowledge Graph

A prototype knowledge-graph system for modeling economic interconnections in the Kenyan market. Tests whether graph-propagation (predicting downstream effects through entity relationships) outperforms simple baselines using historical event data.

## Project Overview

This project builds a directed knowledge graph of Kenyan economic entities (companies, regulators, government agencies, and market participants) with curated relationships. It then simulates a "news expansion agent" that adds temporary event-driven edges, runs a backtest engine against historical events, and compares graph-propagation signals against baseline approaches.

### Key Entities (20 nodes)

| Sector | Entities |
|--------|----------|
| **Telecom** | Safaricom, Airtel Kenya, Telkom Kenya |
| **Banking** | KCB, Equity Bank, Absa Kenya, Cooperative Bank, NCBA, Standard Chartered (UK) |
| **Energy** | KenGen, Kenya Power, Energy Regulatory Commission |
| **Consumer Goods** | BAT Kenya, EABL, British American Tobacco (LSE) |
| **Agriculture** | NCPB, Yara East Africa, Farmers (aggregated) |
| **Fintech** | M-Pesa |
| **Government** | Central Bank of Kenya |

### Relationship Types (21 edges)

- supplier/customer (3), competitor (6), regulator/regulated (6), parent/subsidiary (2), partner (2), investor/investee (1), distributor (1)

## Directory Structure

```
kenya-economic-graph/
├── src/
│   ├── graph_builder.py      # Seed graph construction (20 nodes, 21 edges)
│   ├── data_fetcher.py       # Price data fetching (yfinance + synthetic)
│   ├── expansion_agent.py    # News expansion agent (7 simulated events)
│   ├── backtest.py           # Backtest engine (5 historical events)
│   └── baselines.py          # Baseline comparison (4 approaches)
├── nb/
│   └── exploration.ipynb     # Jupyter notebook walkthrough
├── data/
│   ├── seed_graph.json       # Seed graph (node-link format)
│   ├── seed_graph.gexf       # Seed graph (Gephi-compatible)
│   ├── augmented_graph.json  # Graph with event edges
│   ├── augmented_graph.gexf  # Augmented graph (Gephi)
│   ├── price_data.parquet    # OHLCV price data (34046 rows)
│   └── sparse_nodes.json     # Flagged sparse nodes
├── results/
│   ├── backtest_report.md         # Backtest report
│   ├── backtest_results.csv       # Backtest results (CSV)
│   ├── baseline_comparison.md     # Baseline comparison report
│   ├── seed_graph_visualization.png
│   ├── adjacency_heatmap.png
│   ├── propagation_paths.png
│   └── baseline_comparison_chart.png
├── plans/
│   └── plan.md
├── venv/                    # Python virtual environment
├── requirements.txt
└── README.md
```

## Setup

### Prerequisites

- Python 3.10+
- Virtual environment (recommended)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd kenya-economic-graph

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Build Seed Graph

```bash
python src/graph_builder.py
```

Generates `data/seed_graph.json` and `data/seed_graph.gexf` with 20 entities and 21 curated relationships.

### 2. Fetch Price Data

```bash
python src/data_fetcher.py
```

Fetches historical OHLCV from Yahoo Finance for LSE tickers (BATS.L, STAN.L) and generates synthetic data for NSE entities (which are no longer available on Yahoo Finance post-2024). Saves to `data/price_data.parquet`.

### 3. Run Expansion Agent

```bash
python src/expansion_agent.py
```

Simulates 7 news events and adds temporary propagation edges to the graph. Outputs augmented graph to `data/augmented_graph.json` and `data/augmented_graph.gexf`.

### 4. Run Backtest

```bash
python src/backtest.py
```

Tests 5 historical Kenyan events against the graph, computing propagation scores and comparing against actual price movements. Outputs `results/backtest_report.md` and `results/backtest_results.csv`.

### 5. Run Baseline Comparison

```bash
python src/baselines.py
```

Compares graph-propagation against random, sector-based, and market-cap baselines. Outputs `results/baseline_comparison.md`.

### 6. Explore Notebook

```bash
jupyter notebook nb/exploration.ipynb
```

Or execute directly:

```bash
jupyter nbconvert --to notebook --execute nb/exploration.ipynb
```

## Architecture

### Data Flow

```
Historical Events → Source Entity → BFS Propagation → Predicted Entities
                                                          ↓
Seed Graph (20 nodes, 21 edges) ← Curated Relationships ← Research
                                                          ↓
Price Data (yfinance + synthetic) → Event Window Returns → Actual Returns
                                                          ↓
Compare: Predicted vs Actual → Precision / Recall / F1
```

### Propagation Scoring

Propagation scores are computed as the product of edge weights along the path:

| Relationship Type | Multiplier |
|-------------------|------------|
| parent/subsidiary | 0.90 |
| supplier/customer | 0.85 |
| distributor | 0.80 |
| regulator/regulated | 0.75 |
| competitor | 0.70 |
| investor/investee | 0.65 |
| partner | 0.60 |
| default | 0.50 |

### Backtest Events

1. **CBK Rate Hike 2023** (March 29, 2023) — Base rate raised 75bps to 9.50%
2. **Kenya 2022 General Election** (August 9, 2022) — Pre-election uncertainty
3. **COVID-19 First Lockdown** (March 15, 2020) — Market-wide impact
4. **Fuel Price Spike 2023** (September 14, 2023) — 16% fuel price increase
5. **Safaricom M-Pesa Expansion** (July 1, 2024) — Ethiopia expansion announcement

## Results

### Backtest Performance

| Event | Accuracy | Avg Prop. Score | Avg Return |
|-------|----------|-----------------|------------|
| CBK Rate Hike 2023 | 40.0% | 0.7500 | +1.01% |
| Kenya 2022 General Election | 60.0% | 0.7500 | -0.25% |
| COVID-19 First Lockdown | 50.0% | 0.6429 | +0.87% |
| Safaricom M-Pesa Expansion 2024 | 33.3% | 0.7667 | -1.01% |

### Baseline Comparison

| Approach | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| Graph Propagation | 45.0% | 27.3% | 34.0% |
| Random Baseline | 50.0% | 30.3% | 37.7% |
| Sector-Based | 43.5% | 60.6% | 50.6% |
| Market-Cap Baseline | 40.0% | 24.2% | 30.2% |

### Key Insights

1. **Graph propagation has moderate precision (45%)** but low recall (27.3%) because the small graph (20 nodes, 21 edges) limits propagation breadth.
2. **Sector-based approach has highest recall (60.6%)** and F1 (50.6%) — sector is a strong signal for economic propagation.
3. **Random baseline is surprisingly competitive (50% precision)** — likely because most entities move together in the same market.
4. **Market-cap baseline performs worst (30.2% F1)** — market cap alone is not a strong predictor of economic sensitivity.
5. **The knowledge graph adds value through structure** — propagation paths provide explainable causal chains, even if raw accuracy is moderate.

## Limitations

- **Synthetic price data**: Yahoo Finance removed NSE (.NR suffix) data in 2024-2025. All NSE entities use synthetic data generated from sector-appropriate random walks. Only LSE tickers (BATS.L, STAN.L) fetch real data.
- **Small graph**: 20 nodes and 21 edges limit the propagation depth and breadth.
- **Simplified relationships**: Real economic relationships are more nuanced than single-type edges.
- **No look-ahead bias**: The backtest engine rejects edges with date_confirmed >= event_date.
- **Single random baseline seed**: One random run may not be representative.

## Data Sources

- **Yahoo Finance**: LSE tickers (BATS.L, STAN.L) — historical OHLCV
- **Synthetic data**: NSE tickers and non-listed entities — geometric random walk with sector-appropriate volatility
- **Relationships**: Research from company filings, regulatory reports, and news sources

## License

MIT

## Acknowledgements

- NetworkX for graph infrastructure
- yfinance for market data access
- Kenyan business news sources (Business Daily Africa, The Standard, Nation Africa)