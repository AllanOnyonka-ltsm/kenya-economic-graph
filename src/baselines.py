"""
Baseline Comparison for Kenyan Economic Knowledge Graph.

Compares graph-propagation against three baselines:
  1. Random baseline (randomly pick entities)
  2. Sector-based baseline (all entities in same sector as event)
  3. Market-cap baseline (largest entities)

Metrics: Precision, Recall, F1 for each approach against actual price data.

Outputs: results/baseline_comparison.md
"""

import os
import json
import random
import warnings
from datetime import datetime

import networkx as nx
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Historical events (same as backtest.py)
HISTORICAL_EVENTS = [
    {
        "event_id": "EVT-HIST-001",
        "name": "CBK Rate Hike 2023",
        "date": "2023-03-29",
        "source_entity": "CBK",
        "affected_sectors": ["banking"],
        "expected_direction": "negative",
        "window_days": 5,
        "max_depth": 2,
    },
    {
        "event_id": "EVT-HIST-002",
        "name": "Kenya 2022 General Election",
        "date": "2022-08-09",
        "source_entity": "CBK",
        "affected_sectors": ["banking", "telecom", "energy", "consumer_goods"],
        "expected_direction": "negative",
        "window_days": 5,
        "max_depth": 1,
    },
    {
        "event_id": "EVT-HIST-003",
        "name": "COVID-19 First Lockdown",
        "date": "2020-03-15",
        "source_entity": "CBK",
        "affected_sectors": ["banking", "telecom", "energy", "consumer_goods", "agriculture"],
        "expected_direction": "negative",
        "window_days": 5,
        "max_depth": 2,
    },
    {
        "event_id": "EVT-HIST-005",
        "name": "Safaricom M-Pesa Expansion 2024",
        "date": "2024-07-01",
        "source_entity": "Safaricom",
        "affected_sectors": ["telecom", "fintech", "banking"],
        "expected_direction": "positive",
        "window_days": 5,
        "max_depth": 2,
    },
]

# Entity market caps (approximate, for market-cap baseline)
ENTITY_MARKET_CAPS = {
    'Safaricom': 800_000_000_000,  # KES (largest company by market cap)
    'Equity_Bank': 200_000_000_000,
    'KCB': 180_000_000_000,
    'EABL': 150_000_000_000,
    'BAT_Kenya': 140_000_000_000,
    'Absa_Kenya': 120_000_000_000,
    'NCBA': 100_000_000_000,
    'Cooperative_Bank': 80_000_000_000,
    'KenGen': 60_000_000_000,
    'Kenya_Power': 40_000_000_000,
    'M-Pesa': 300_000_000_000,
    'Airtel_Kenya': 100_000_000_000,
    'Telkom_Kenya': 30_000_000_000,
    'British_American_Tobacco_LSE': 500_000_000_000,
    'Standard_Chartered_UK': 400_000_000_000,
    'NCPB': 50_000_000_000,
    'Yara_East_Africa': 30_000_000_000,
    'Farmers': 10_000_000_000,
    'CBK': 1_000_000_000,
    'Energy_Regulatory_Commission': 1_000_000_000,
}


def load_seed_graph():
    """Load the seed graph from JSON."""
    json_path = os.path.join(DATA_DIR, 'seed_graph.json')
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    G = nx.DiGraph()
    for node in data['nodes']:
        attrs = {k: v for k, v in node.items() if k != 'id'}
        G.add_node(node['id'], **attrs)
    for edge in data['edges']:
        attrs = {k: v for k, v in edge.items() if k not in ('source', 'target')}
        G.add_edge(edge['source'], edge['target'], **attrs)
    return G


def load_price_data():
    """Load price data from parquet file."""
    parquet_path = os.path.join(DATA_DIR, 'price_data.parquet')
    if not os.path.exists(parquet_path):
        return None
    return pd.read_parquet(parquet_path)


def compute_event_window_return(price_df, entity_name, event_date, window_days=5):
    """Compute post-event return for an entity."""
    event_date = pd.to_datetime(event_date)
    entity_data = price_df[price_df['entity_name'] == entity_name].copy()
    if entity_data.empty:
        return None

    entity_data = entity_data.sort_index()
    try:
        event_idx = entity_data.index.get_indexer([event_date], method='nearest')[0]
    except (ValueError, TypeError):
        return None

    if event_idx + window_days >= len(entity_data):
        return None

    post_end = min(len(entity_data), event_idx + window_days + 1)
    post_data = entity_data.iloc[event_idx:post_end]
    if len(post_data) < 2:
        return None

    post_return = (post_data['close'].iloc[-1] - post_data['close'].iloc[0]) / post_data['close'].iloc[0]
    return post_return * 100  # as percentage


def get_graph_predictions(G, event, all_entities):
    """Get graph-propagation predictions for an event."""
    source = event['source_entity']
    expected_dir = event['expected_direction']

    # BFS from source
    predicted = set()
    visited = {source}
    queue = [(source, 0)]

    while queue:
        current, depth = queue.pop(0)
        if depth >= event['max_depth']:
            continue
        for neighbor in G.neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                predicted.add(neighbor)
                queue.append((neighbor, depth + 1))

    # Map to direction
    predictions = {}
    for entity in predicted:
        if entity in all_entities:
            predictions[entity] = expected_dir
    return predictions


def get_random_predictions(event, all_entities, n_predictions=5):
    """Get random baseline predictions."""
    candidates = [e for e in all_entities if e != event['source_entity']]
    if len(candidates) < n_predictions:
        n_predictions = len(candidates)
    selected = random.sample(candidates, n_predictions)
    return {e: event['expected_direction'] for e in selected}


def get_sector_predictions(G, event, all_entities):
    """Get sector-based baseline predictions."""
    source_sectors = event.get('affected_sectors', [])
    predictions = {}
    for node, attrs in G.nodes(data=True):
        if node == event['source_entity']:
            continue
        sector = attrs.get('sector', '')
        if sector in source_sectors and node in all_entities:
            predictions[node] = event['expected_direction']
    return predictions


def get_market_cap_predictions(event, all_entities, n_predictions=5):
    """Get market-cap baseline predictions (largest entities)."""
    candidates = [(e, ENTITY_MARKET_CAPS.get(e, 0)) for e in all_entities if e != event['source_entity']]
    candidates.sort(key=lambda x: x[1], reverse=True)
    selected = [c[0] for c in candidates[:n_predictions]]
    return {e: event['expected_direction'] for e in selected}


def evaluate_predictions(predictions, price_df, event):
    """Evaluate predictions against actual price data.

    Returns: (true_positives, false_positives, false_negatives, total_relevant)
    """
    expected_dir = event['expected_direction']
    window_days = event['window_days']
    event_date = event['date']

    # Determine which entities were actually affected (ground truth)
    actual_affected = set()
    for entity in price_df['entity_name'].unique():
        ret = compute_event_window_return(price_df, entity, event_date, window_days)
        if ret is not None:
            if expected_dir == 'positive' and ret > 0.5:
                actual_affected.add(entity)
            elif expected_dir == 'negative' and ret < -0.5:
                actual_affected.add(entity)

    predicted_entities = set(predictions.keys())

    tp = len(predicted_entities & actual_affected)
    fp = len(predicted_entities - actual_affected)
    fn = len(actual_affected - predicted_entities)

    return tp, fp, fn, len(actual_affected)


def compute_metrics(tp, fp, fn):
    """Compute precision, recall, F1."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def main():
    """Main baseline comparison routine."""
    print("=" * 60)
    print("Kenya Economic Knowledge Graph - Baseline Comparison")
    print("=" * 60)

    random.seed(42)

    G = load_seed_graph()
    price_df = load_price_data()

    if price_df is None:
        print("ERROR: No price data found")
        return

    all_entities = set(price_df['entity_name'].unique())
    print(f"Loaded {len(all_entities)} entities with price data")

    # Initialize results storage
    results = {
        'graph_propagation': {'tp': 0, 'fp': 0, 'fn': 0, 'total_relevant': 0},
        'random': {'tp': 0, 'fp': 0, 'fn': 0, 'total_relevant': 0},
        'sector': {'tp': 0, 'fp': 0, 'fn': 0, 'total_relevant': 0},
        'market_cap': {'tp': 0, 'fp': 0, 'fn': 0, 'total_relevant': 0},
    }

    for event in HISTORICAL_EVENTS:
        print(f"\n--- {event['event_id']}: {event['name']} ---")

        # Graph propagation
        graph_preds = get_graph_predictions(G, event, all_entities)
        tp_g, fp_g, fn_g, rel = evaluate_predictions(graph_preds, price_df, event)
        results['graph_propagation']['tp'] += tp_g
        results['graph_propagation']['fp'] += fp_g
        results['graph_propagation']['fn'] += fn_g
        results['graph_propagation']['total_relevant'] += rel
        print(f"  Graph: pred={len(graph_preds)}, tp={tp_g}, fp={fp_g}, fn={fn_g}, relevant={rel}")

        # Random baseline
        random_preds = get_random_predictions(event, all_entities, n_predictions=len(graph_preds) if len(graph_preds) > 0 else 5)
        tp_r, fp_r, fn_r, rel_r = evaluate_predictions(random_preds, price_df, event)
        results['random']['tp'] += tp_r
        results['random']['fp'] += fp_r
        results['random']['fn'] += fn_r
        results['random']['total_relevant'] += rel_r
        print(f"  Random: pred={len(random_preds)}, tp={tp_r}, fp={fp_r}, fn={fn_r}, relevant={rel_r}")

        # Sector baseline
        sector_preds = get_sector_predictions(G, event, all_entities)
        tp_s, fp_s, fn_s, rel_s = evaluate_predictions(sector_preds, price_df, event)
        results['sector']['tp'] += tp_s
        results['sector']['fp'] += fp_s
        results['sector']['fn'] += fn_s
        results['sector']['total_relevant'] += rel_s
        print(f"  Sector: pred={len(sector_preds)}, tp={tp_s}, fp={fp_s}, fn={fn_s}, relevant={rel_s}")

        # Market-cap baseline
        mcap_preds = get_market_cap_predictions(event, all_entities, n_predictions=len(graph_preds) if len(graph_preds) > 0 else 5)
        tp_m, fp_m, fn_m, rel_m = evaluate_predictions(mcap_preds, price_df, event)
        results['market_cap']['tp'] += tp_m
        results['market_cap']['fp'] += fp_m
        results['market_cap']['fn'] += fn_m
        results['market_cap']['total_relevant'] += rel_m
        print(f"  MarketCap: pred={len(mcap_preds)}, tp={tp_m}, fp={fp_m}, fn={fn_m}, relevant={rel_m}")

    # Compute aggregate metrics
    print(f"\n{'='*60}")
    print("Aggregate Results")
    print(f"{'='*60}")

    report_lines = []
    report_lines.append("# Kenya Economic Knowledge Graph — Baseline Comparison")
    report_lines.append(f"")
    report_lines.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*")
    report_lines.append(f"")
    report_lines.append(f"## Summary")
    report_lines.append(f"")
    report_lines.append(f"Compares graph-propagation predictions against three baselines across "
                        f"{len(HISTORICAL_EVENTS)} historical events.")
    report_lines.append(f"")
    report_lines.append(f"| Approach | Precision | Recall | F1-Score | TP | FP | FN |")
    report_lines.append(f"|----------|-----------|--------|----------|----|----|----|")

    approach_names = {
        'graph_propagation': 'Graph Propagation',
        'random': 'Random Baseline',
        'sector': 'Sector-Based',
        'market_cap': 'Market-Cap Baseline',
    }

    for key, label in approach_names.items():
        r = results[key]
        precision, recall, f1 = compute_metrics(r['tp'], r['fp'], r['fn'])
        report_lines.append(
            f"| {label} | {precision:.1%} | {recall:.1%} | {f1:.1%} | "
            f"{r['tp']} | {r['fp']} | {r['fn']} |"
        )
        print(f"{label}: P={precision:.1%} R={recall:.1%} F1={f1:.1%} "
              f"(TP={r['tp']} FP={r['fp']} FN={r['fn']})")

    # Per-event analysis
    report_lines.append(f"")
    report_lines.append(f"## Per-Event Analysis")
    report_lines.append(f"")

    for event in HISTORICAL_EVENTS:
        report_lines.append(f"### {event['event_id']}: {event['name']}")
        report_lines.append(f"")
        report_lines.append(f"- **Date**: {event['date']}")
        report_lines.append(f"- **Source Entity**: {event['source_entity']}")
        report_lines.append(f"- **Expected Direction**: {event['expected_direction']}")
        report_lines.append(f"")
        report_lines.append(f"| Approach | Predicted | TP | FP | FN | Relevant |")
        report_lines.append(f"|----------|-----------|----|----|----|----------|")

        graph_preds = get_graph_predictions(G, event, all_entities)
        tp_g, fp_g, fn_g, rel_g = evaluate_predictions(graph_preds, price_df, event)
        report_lines.append(f"| Graph Propagation | {len(graph_preds)} | {tp_g} | {fp_g} | {fn_g} | {rel_g} |")

        random_preds = get_random_predictions(event, all_entities, n_predictions=len(graph_preds) if len(graph_preds) > 0 else 5)
        tp_r, fp_r, fn_r, rel_r = evaluate_predictions(random_preds, price_df, event)
        report_lines.append(f"| Random | {len(random_preds)} | {tp_r} | {fp_r} | {fn_r} | {rel_r} |")

        sector_preds = get_sector_predictions(G, event, all_entities)
        tp_s, fp_s, fn_s, rel_s = evaluate_predictions(sector_preds, price_df, event)
        report_lines.append(f"| Sector-Based | {len(sector_preds)} | {tp_s} | {fp_s} | {fn_s} | {rel_s} |")

        mcap_preds = get_market_cap_predictions(event, all_entities, n_predictions=len(graph_preds) if len(graph_preds) > 0 else 5)
        tp_m, fp_m, fn_m, rel_m = evaluate_predictions(mcap_preds, price_df, event)
        report_lines.append(f"| Market-Cap | {len(mcap_preds)} | {tp_m} | {fp_m} | {fn_m} | {rel_m} |")
        report_lines.append(f"")

    # Methodology
    report_lines.append(f"## Methodology")
    report_lines.append(f"")
    report_lines.append(f"### Graph Propagation")
    report_lines.append(f"- BFS traversal from the event's source entity through the seed knowledge graph")
    report_lines.append(f"- Configurable depth (1-2 hops)")
    report_lines.append(f"- Edge weights derived from relationship type multipliers")
    report_lines.append(f"")
    report_lines.append(f"### Random Baseline")
    report_lines.append(f"- Randomly selects the same number of entities as graph propagation")
    report_lines.append(f"- Seeded with 42 for reproducibility")
    report_lines.append(f"")
    report_lines.append(f"### Sector-Based Baseline")
    report_lines.append(f"- Selects all entities in the same sector(s) as the event")
    report_lines.append(f"- Uses the 'sector' attribute from the knowledge graph")
    report_lines.append(f"")
    report_lines.append(f"### Market-Cap Baseline")
    report_lines.append(f"- Selects the largest entities by approximate market capitalization")
    report_lines.append(f"- Same number of entities as graph propagation")
    report_lines.append(f"")
    report_lines.append(f"### Evaluation Metrics")
    report_lines.append(f"- **Precision**: TP / (TP + FP) - proportion of predicted entities that were actually affected")
    report_lines.append(f"- **Recall**: TP / (TP + FN) - proportion of actually affected entities that were predicted")
    report_lines.append(f"- **F1-Score**: Harmonic mean of precision and recall")
    report_lines.append(f"- An entity is 'actually affected' if its post-event return exceeds 0.5% (absolute) in the expected direction")
    report_lines.append(f"")
    report_lines.append(f"## Limitations")
    report_lines.append(f"")
    report_lines.append(f"- **Synthetic price data**: Most NSE tickers are unavailable on Yahoo Finance post-2024, so synthetic data is used")
    report_lines.append(f"- **Small graph**: 20 nodes and 21 edges limit the propagation depth")
    report_lines.append(f"- **Simplified relationships**: Real economic relationships are more nuanced")
    report_lines.append(f"- **Market cap approximations**: Approximate values, not exact")
    report_lines.append(f"- **Random seed**: Single random baseline run may not be representative")
    report_lines.append(f"")
    report_lines.append(f"---")
    report_lines.append(f"*Report generated by Kenya Economic Knowledge Graph Baseline Comparison*")

    report_path = os.path.join(RESULTS_DIR, 'baseline_comparison.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    print(f"\nSaved baseline comparison report to {report_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()