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
import statistics
import warnings
from datetime import datetime

import pandas as pd

from propagation import (
    HISTORICAL_EVENTS, RESULTS_DIR,
    bfs_propagate, is_priceable, load_price_data, load_seed_graph,
)

warnings.filterwarnings('ignore')

RANDOM_DRAWS = 1000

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
    'British_American_Tobacco_LSE': 500_000_000_000,
    'Standard_Chartered_UK': 400_000_000_000,
}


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
    propagated = bfs_propagate(
        G, event['source_entity'], event['date'],
        max_depth=event['max_depth'],
        confidence_threshold=event['confidence_threshold'],
    )
    return {p['entity']: event['expected_direction']
            for p in propagated if p['entity'] in all_entities}


def get_random_predictions(event, all_entities, rng, n_predictions=5):
    """Get random baseline predictions."""
    candidates = sorted(e for e in all_entities if e != event['source_entity'])
    if len(candidates) < n_predictions:
        n_predictions = len(candidates)
    selected = rng.sample(candidates, n_predictions)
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


def missing_market_caps(event, all_entities):
    return sorted(e for e in all_entities
                  if e != event['source_entity'] and e not in ENTITY_MARKET_CAPS)


def get_market_cap_predictions(event, all_entities, n_predictions=5):
    """Get market-cap baseline predictions (largest entities)."""
    candidates = sorted((e for e in all_entities if e != event['source_entity']),
                        key=lambda e: ENTITY_MARKET_CAPS[e], reverse=True)
    return {e: event['expected_direction'] for e in candidates[:n_predictions]}


def evaluate_predictions(predictions, price_df, event, all_entities):
    """Evaluate predictions against actual price data.

    Returns: (true_positives, false_positives, false_negatives, total_relevant)
    """
    expected_dir = event['expected_direction']
    window_days = event['window_days']
    event_date = event['date']

    # Determine which entities were actually affected (ground truth)
    actual_affected = set()
    for entity in all_entities - {event['source_entity']}:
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


def format_metric(numerator_exists, value):
    return f"{value:.1%}" if numerator_exists else "n/a"


def metric_cells(counts):
    precision, recall, f1 = compute_metrics(counts['tp'], counts['fp'], counts['fn'])
    has_predictions = counts['tp'] + counts['fp'] > 0
    has_relevant = counts['tp'] + counts['fn'] > 0
    return {
        'precision': precision if has_predictions else None,
        'recall': recall if has_relevant else None,
        'f1': f1 if has_predictions and has_relevant else None,
    }


def evaluate_random(event, price_df, all_entities, n_predictions, rngs):
    """One evaluation per seeded draw."""
    return [
        evaluate_predictions(
            get_random_predictions(event, all_entities, rng, n_predictions),
            price_df, event, all_entities)
        for rng in rngs
    ]


def main():
    """Main baseline comparison routine."""
    print("=" * 60)
    print("Kenya Economic Knowledge Graph - Baseline Comparison")
    print("=" * 60)

    G = load_seed_graph()
    price_df, synthetic_only = load_price_data()
    all_entities = {e for e in price_df['entity_name'].unique() if is_priceable(G, e)}
    print(f"Loaded {len(all_entities)} priceable entities with real price data; "
          f"excluded {len(synthetic_only)} synthetic-only entities")

    totals = {key: {'tp': 0, 'fp': 0, 'fn': 0} for key in ('graph_propagation', 'sector', 'market_cap')}
    rngs = [random.Random(seed) for seed in range(RANDOM_DRAWS)]
    random_totals = [{'tp': 0, 'fp': 0, 'fn': 0} for _ in rngs]
    market_cap_missing = set()
    exhaustive_events = []
    per_event = []

    for event in HISTORICAL_EVENTS:
        print(f"\n--- {event['event_id']}: {event['name']} ---")
        graph_preds = get_graph_predictions(G, event, all_entities)
        size = len(graph_preds) or 5
        rows = []
        if size >= len(all_entities - {event['source_entity']}):
            exhaustive_events.append(event['event_id'])

        def record(key, label, predictions):
            tp, fp, fn, relevant = evaluate_predictions(predictions, price_df, event, all_entities)
            for name, value in (('tp', tp), ('fp', fp), ('fn', fn)):
                totals[key][name] += value
            rows.append((label, str(len(predictions)), str(tp), str(fp), str(fn), str(relevant)))
            print(f"  {label}: pred={len(predictions)}, tp={tp}, fp={fp}, fn={fn}, relevant={relevant}")

        record('graph_propagation', 'Graph Propagation', graph_preds)

        draws = evaluate_random(event, price_df, all_entities, size, rngs)
        for total, (tp, fp, fn, _) in zip(random_totals, draws):
            total['tp'] += tp
            total['fp'] += fp
            total['fn'] += fn
        means = [statistics.mean(d[i] for d in draws) for i in range(4)]
        predicted = min(size, len(all_entities - {event['source_entity']}))
        rows.append(('Random (mean)', str(predicted), *(f"{v:.2f}" for v in means[:3]), f"{means[3]:.0f}"))

        record('sector', 'Sector-Based', get_sector_predictions(G, event, all_entities))

        missing = missing_market_caps(event, all_entities)
        if missing:
            market_cap_missing.update(missing)
        else:
            record('market_cap', 'Market-Cap', get_market_cap_predictions(event, all_entities, size))

        per_event.append((event, rows))

    summary = {}
    for key, label in (('graph_propagation', 'Graph Propagation'), ('sector', 'Sector-Based'),
                       ('market_cap', 'Market-Cap Baseline')):
        if key == 'market_cap' and market_cap_missing:
            continue
        summary[label] = {**metric_cells(totals[key]), **totals[key]}

    draw_cells = [metric_cells(total) for total in random_totals]
    random_summary = {}
    for metric in ('precision', 'recall', 'f1'):
        values = [c[metric] for c in draw_cells if c[metric] is not None]
        random_summary[metric] = statistics.mean(values) if values else None
        random_summary[f'{metric}_std'] = statistics.pstdev(values) if values else None
    for name in ('tp', 'fp', 'fn'):
        random_summary[name] = statistics.mean(total[name] for total in random_totals)
    summary['Random Baseline'] = random_summary

    notes = []
    if not all_entities:
        notes.append("No entity has real price data, so nothing was evaluated.")
    if all_entities and exhaustive_events:
        notes.append("Random baseline selects every candidate, so it is not random, for: "
                     f"{', '.join(exhaustive_events)}.")
    if market_cap_missing:
        notes.append("Market-cap baseline not computed: no market cap value for "
                     f"{', '.join(sorted(market_cap_missing))}.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, 'baseline_comparison.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'priced_entities': sorted(all_entities),
            'excluded_synthetic_only': sorted(synthetic_only),
            'notes': notes,
            'approaches': summary,
        }, f, indent=2)

    report_path = os.path.join(RESULTS_DIR, 'baseline_comparison.md')
    write_report(report_path, summary, per_event, notes, G, all_entities, synthetic_only)
    print(f"\nSaved baseline comparison to {report_path} and {json_path}")
    print(f"{'='*60}")


def write_report(path, summary, per_event, notes, G, all_entities, synthetic_only):
    lines = [
        "# Kenya Economic Knowledge Graph — Baseline Comparison",
        "",
        f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
        "## Summary",
        "",
        f"Compares graph-propagation predictions against baselines across "
        f"{len(HISTORICAL_EVENTS)} historical events.",
        "",
        f"Entities with real price data: {len(all_entities)}. "
        f"Excluded synthetic-only entities: {len(synthetic_only)}.",
        "",
        "| Approach | Precision | Recall | F1-Score | TP | FP | FN |",
        "|----------|-----------|--------|----------|----|----|----|",
    ]
    for label, row in summary.items():
        cells = [format_metric(row[m] is not None, row[m]) for m in ('precision', 'recall', 'f1')]
        counts = [f"{row[n]:g}" for n in ('tp', 'fp', 'fn')]
        lines.append(f"| {label} | {' | '.join(cells + counts)} |")

    spread = summary['Random Baseline']
    if spread['f1_std'] is not None:
        lines += ["", f"Random baseline F1 standard deviation over {RANDOM_DRAWS} draws: {spread['f1_std']:.1%}."]
    if notes:
        lines += [""] + [f"- {note}" for note in notes]

    lines += ["", "## Per-Event Analysis", ""]
    for event, rows in per_event:
        lines += [
            f"### {event['event_id']}: {event['name']}",
            "",
            f"- **Date**: {event['date']}",
            f"- **Source Entity**: {event['source_entity']}",
            f"- **Expected Direction**: {event['expected_direction']}",
            "",
            "| Approach | Predicted | TP | FP | FN | Relevant |",
            "|----------|-----------|----|----|----|----------|",
        ]
        lines += [f"| {' | '.join(row)} |" for row in rows]
        lines.append("")

    lines += [
        "## Methodology",
        "",
        "- Graph propagation uses the same function, depth and confidence threshold as the backtest.",
        f"- Random baseline averages {RANDOM_DRAWS} seeded draws of the same size as the graph "
        "prediction (5 when the graph predicts nothing).",
        "- Sector baseline selects all entities in the event's affected sectors.",
        "- An entity is affected if its post-event return exceeds 0.5% in the expected direction.",
        "- The event source, regulators, agencies, cooperatives and products are not scored.",
        "",
        "## Limitations",
        "",
        "- Synthetic prices are excluded, so entities without real price history are not scored.",
        f"- The graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.",
        "- Market cap values are undated approximations.",
    ]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
