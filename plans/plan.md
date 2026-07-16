# Kenya Economic Knowledge Graph — Prototype

## Goal
Build a prototype knowledge-graph tool for modeling economic interconnections in the Kenyan market, with graph-propagation backtesting against historical events.

## Research Summary
- **NSE Ticker Symbols (yfinance)**: SCOM.NR (Safaricom), KCB.NR (KCB), EQTY.NR (Equity Bank), ABSA.NR (Absa Kenya), BAT.NR (BAT Kenya), EABL.NR (EABL), KEGN.NR (KenGen), KPLC.NR (Kenya Power), COOP.NR (Co-operative Bank), NCBA.NR (NCBA Group) — all confirmed functional on yfinance with `.NR` suffix.
- **Non-listed entities**: NCPB (govt board), Yara East Africa (private), Airtel Kenya (subsidiary), Telkom Kenya (govt-owned), tea/coffee cooperatives (decentralized) — these need synthetic proxy data.
- **Key relationships verified**: KCB-Safaricom partnership (KCB-M-Pesa, 2014); KenGen supplies ~60% of Kenya's electricity to Kenya Power (customer relationship); EABL sources barley from Kenyan farmers via KBL/EAML; BAT Kenya is a subsidiary of British American Tobacco (LSE: BATS); Safaricom-Airtel are direct competitors; NCPB distributes subsidized fertilizer to farmers.
- **RSS Feeds**: Business Daily Africa (businessdailyafrica.com/latestrss.rss), The Standard (standardmedia.co.ke/rss/headlines.php), Nation Media group available.
- **Historical events for backtest**: CBK rate changes (e.g., Oct 2024 cut to 12.00%), Safaricom M-Pesa expansion announcements, NCPB fertilizer subsidy program rollout, KenGen debt dispute with Kenya Power.
- **No GPU available** — all NLP must be CPU-light (spaCy NER + pattern matching, no fine-tuning).

## Approach
Build bottom-up: (1) seed graph with curated relationships, (2) light agent pipeline for news-based candidate extraction, (3) time-honest backtesting engine, (4) baseline comparison, (5) full notebook walkthrough. All Python, CPU-only, free data sources.

## Subtasks
1. **Seed graph construction** — Write `src/graph_builder.py` and `src/data_fetcher.py`. Create NetworkX graph with 15-20 curated Kenyan entity relationships. Generate `data/seed_graph.json` and `data/seed_graph.gexf`. Each edge has entity_a, entity_b, relationship_type, source, date_confirmed. Include all listed entities + NCPB, Yara, Airtel, cooperatives, BAT LSE bridge.
2. **Price data fetching** — Write `src/data_fetcher.py` (rename to `src/data_fetcher.py`). Use yfinance for NSE tickers with `.NR` suffix. For non-listed entities, generate synthetic proxy data from correlated tickers or random walk. Save to `data/price_data/`. Flag sparse nodes (<20 observations) in `data/sparse_nodes.json`.
3. **Expansion agent** — Write `src/expansion_agent.py`. RSS feed reader for Business Daily, The Standard, Nation. spaCy NER + pattern matching to extract entity-relationship triples. Confidence scoring (0.9+ explicit, 0.6-0.8 co-movement, 0.3-0.5 co-occurrence, <0.3 discard). Output `data/candidate_edges.json` with status: "pending_review".
4. **Backtest engine** — Write `src/backtest.py`. Accept 3-5 historical events. Identify affected seed nodes, find downstream nodes with edges predating event, pull price data, measure 5/10/30-day post-event windows. Direction + magnitude. Output `results/backtest_results.json`.
5. **Baseline comparison** — Write `src/baselines.py`. Compare graph-propagation against: random node selection, price correlation baseline, buy-and-hold of source node. Directional accuracy (precision/recall). Output `results/baseline_comparison.md`.
6. **Notebook walkthrough** — Write `nb/exploration.ipynb` with cells documenting the full pipeline.
7. **README + requirements** — Write `README.md` and `requirements.txt`.
8. **GitHub push** — Initialize git repo, commit, push to origin `kenya-economic-graph`.

## Deliverables
| File Path | Description |
|-----------|-------------|
| kenya-economic-graph/src/graph_builder.py | Seed graph construction + entity definitions |
| kenya-economic-graph/src/data_fetcher.py | yfinance + synthetic data fetching |
| kenya-economic-graph/src/expansion_agent.py | News scraping, NER, candidate extraction |
| kenya-economic-graph/src/backtest.py | Time-honest backtesting engine |
| kenya-economic-graph/src/baselines.py | Baseline comparison logic |
| kenya-economic-graph/data/seed_graph.json | Seed graph edges (JSON) |
| kenya-economic-graph/data/seed_graph.gexf | Seed graph (GEXF for Gephi) |
| kenya-economic-graph/data/candidate_edges.json | Agent-extracted candidate edges |
| kenya-economic-graph/data/sparse_nodes.json | Flagged sparse data nodes |
| kenya-economic-graph/data/price_data/ | Historical price data files |
| kenya-economic-graph/results/backtest_results.json | Backtest output |
| kenya-economic-graph/results/baseline_comparison.md | Comparison report |
| kenya-economic-graph/nb/exploration.ipynb | Full pipeline walkthrough |
| kenya-economic-graph/README.md | Setup, methodology, limitations |
| kenya-economic-graph/requirements.txt | Python dependencies |

## Evaluation Criteria
- Seed graph has ≥15 edges with all required fields (entity_a, entity_b, relationship_type, source, date_confirmed)
- Candidate extraction parses at least one RSS feed, produces structured output with confidence scores
- Backtest runs on ≥3 events, rejects any edge with date_confirmed >= event_date (no look-ahead)
- Baseline comparison produces directional accuracy metrics (precision/recall)
- All code runs CPU-only
- GitHub repo initialized and pushed

## Notes
- Windows environment (c:\Users\Allan_ltsm\Downloads\kenya-economic-graph)
- No GPU — use spaCy small model (en_core_web_sm) for NER
- yfinance tickers use .NR suffix for NSE
- Synthetic proxy data for non-listed entities using correlated NSE tickers or geometric random walk
- GitHub integration available via pre-configured credentials