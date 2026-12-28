"""
Backtest Engine for Kenyan Economic Knowledge Graph.

Tests graph-propagation predictions against actual historical price data
for 3-5 real Kenyan economic events.

Uses BFS/DFS on the seed graph to identify downstream affected entities,
computes propagation scores, and compares against actual price movements.

Outputs: results/backtest_report.md, results/backtest_results.csv
"""

import os
import warnings
from datetime import datetime

import pandas as pd

from propagation import (
    HISTORICAL_EVENTS, RELATIONSHIP_MULTIPLIERS, RESULTS_DIR,
    bfs_propagate, is_priceable, load_price_data, load_seed_graph,
)

warnings.filterwarnings('ignore')

CSV_COLUMNS = [
    'event_id', 'event_name', 'entity', 'propagation_score', 'depth', 'path',
    'expected_direction', 'direction_match', 'post_event_return',
    'pre_event_return', 'event_window_return', 'event_volatility',
    'pre_close', 'post_close', 'data_points_pre', 'data_points_post',
    'event_date'
]


def compute_event_window_returns(price_df, entity_name, event_date, window_days=5):
    """Compute actual returns over the event window (±window_days trading days).

    Returns dict with pre-event, event-day, and post-event metrics.
    """
    event_date = pd.to_datetime(event_date)

    # Get data for this entity
    entity_data = price_df[price_df['entity_name'] == entity_name].copy()
    if entity_data.empty:
        return None

    # Sort by date
    entity_data = entity_data.sort_index()

    # Find the closest trading day to the event
    try:
        event_idx = entity_data.index.get_indexer([event_date], method='nearest')[0]
    except (ValueError, TypeError):
        return None

    if event_idx < window_days or event_idx + window_days >= len(entity_data):
        return None  # Not enough data around the event

    # Pre-event window
    pre_start = max(0, event_idx - window_days)
    pre_data = entity_data.iloc[pre_start:event_idx]
    if pre_data.empty:
        return None

    pre_return = (pre_data['close'].iloc[-1] - pre_data['close'].iloc[0]) / pre_data['close'].iloc[0]

    # Post-event window
    post_end = min(len(entity_data), event_idx + window_days + 1)
    post_data = entity_data.iloc[event_idx:post_end]
    if post_data.empty or len(post_data) < 2:
        return None

    post_return = (post_data['close'].iloc[-1] - post_data['close'].iloc[0]) / post_data['close'].iloc[0]

    # Event window (pre to post)
    event_window_data = entity_data.iloc[pre_start:post_end]
    event_return = (event_window_data['close'].iloc[-1] - event_window_data['close'].iloc[0]) / event_window_data['close'].iloc[0]

    # Volatility (daily std of returns over the window)
    daily_returns = entity_data['close'].pct_change().dropna()
    event_volatility = daily_returns.iloc[max(0, pre_start):post_end].std()

    return {
        'entity': entity_name,
        'event_date': event_date.strftime('%Y-%m-%d'),
        'pre_event_return': round(pre_return * 100, 2),  # as percentage
        'post_event_return': round(post_return * 100, 2),
        'event_window_return': round(event_return * 100, 2),
        'event_volatility': round(event_volatility * 100, 2),
        'pre_close': round(pre_data['close'].iloc[-1], 2),
        'post_close': round(post_data['close'].iloc[-1], 2),
        'data_points_pre': len(pre_data),
        'data_points_post': len(post_data),
    }


def compute_propagation_direction(expected_direction, actual_return):
    """Check if the actual price movement matches the expected direction."""
    if expected_direction == 'positive':
        return actual_return > 0.5  # at least 0.5% positive to count
    elif expected_direction == 'negative':
        return actual_return < -0.5  # at least 0.5% negative to count
    return False


def main():
    """Main backtest routine."""
    print("=" * 60)
    print("Kenya Economic Knowledge Graph - Backtest Engine")
    print("=" * 60)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load graph and price data
    G = load_seed_graph()
    print(f"Loaded seed graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    price_df, synthetic_only = load_price_data()
    print(f"Loaded real price data: {len(price_df)} rows, {price_df['entity_name'].nunique()} entities")

    all_results = []
    excluded_pairs = 0
    unscored_events = []

    for event in HISTORICAL_EVENTS:
        print(f"\n--- {event['event_id']}: {event['name']} ---")
        print(f"  Date: {event['date']}")
        print(f"  Source Entity: {event['source_entity']}")
        print(f"  Expected Direction: {event['expected_direction']}")

        # Step 1: BFS propagation from source entity
        propagated = bfs_propagate(
            G, event['source_entity'], event['date'],
            max_depth=event['max_depth'],
            confidence_threshold=event['confidence_threshold']
        )

        propagated = [p for p in propagated if is_priceable(G, p['entity'])]
        if not propagated:
            print("  No priceable entities reached")
            unscored_events.append(f"{event['event_id']}: {event['name']} (no predictions)")
            continue

        excluded = sum(p['entity'] in synthetic_only for p in propagated)
        excluded_pairs += excluded
        print(f"  Excluded synthetic-only pairs: {excluded}")

        print(f"  Propagated entities ({len(propagated)}):")
        for p in propagated:
            print(f"    {p['entity']}: depth={p['depth']}, score={p['propagation_score']:.4f}")

        # Step 2: Compute actual returns for each propagated entity
        event_results = []
        for p in propagated:
            returns = compute_event_window_returns(
                price_df, p['entity'], event['date'],
                window_days=event['window_days']
            )
            if returns is not None:
                direction_match = compute_propagation_direction(
                    event['expected_direction'], returns['post_event_return']
                )
                returns['propagation_score'] = p['propagation_score']
                returns['depth'] = p['depth']
                returns['path'] = p['path']
                returns['event_id'] = event['event_id']
                returns['event_name'] = event['name']
                returns['expected_direction'] = event['expected_direction']
                returns['direction_match'] = direction_match
                event_results.append(returns)

        if event_results:
            df_event = pd.DataFrame(event_results)
            df_event = df_event.sort_values('propagation_score', ascending=False)
            matches = df_event['direction_match'].sum()
            total = len(df_event)
            print(f"  Direction matches: {matches}/{total} "
                  f"({matches / total:.1%})")

            # Show top 3 by propagation score
            print(f"  Top matches (by propagation score):")
            for _, row in df_event.head(5).iterrows():
                match_str = '[OK]' if row['direction_match'] else '[NO]'
                print(f"    {match_str} {row['entity']}: "
                      f"score={row['propagation_score']:.4f}, "
                      f"post-return={row['post_event_return']:+.2f}%")

            all_results.extend(event_results)
        else:
            print("  No price data available for propagated entities")
            unscored_events.append(
                f"{event['event_id']}: {event['name']} "
                f"({len(propagated)} predictions, none with real prices)")

    results_df = pd.DataFrame(all_results, columns=CSV_COLUMNS)
    csv_path = os.path.join(RESULTS_DIR, 'backtest_results.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved backtest results CSV to {csv_path}")

    report_path = generate_report(results_df, G, excluded_pairs, unscored_events)
    print(f"Saved backtest report to {report_path}")
    print(f"\n{'='*60}")


def generate_report(results_df, G, excluded_pairs, unscored_events):
    """Generate a comprehensive markdown backtest report."""
    report_path = os.path.join(RESULTS_DIR, 'backtest_report.md')

    lines = []
    lines.append("# Kenya Economic Knowledge Graph — Backtest Report")
    lines.append(f"")
    lines.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*")
    lines.append(f"")
    lines.append(f"## Summary")
    lines.append(f"")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")

    total_events = results_df['event_id'].nunique()
    total_entities_tested = len(results_df)
    total_matches = results_df['direction_match'].sum()
    accuracy = total_matches / total_entities_tested * 100 if total_entities_tested > 0 else 0

    lines.append(f"| Events tested | {total_events} |")
    lines.append(f"| Total entity-event pairs | {total_entities_tested} |")
    lines.append(f"| Direction matches | {total_matches} |")
    accuracy_text = f"{accuracy:.1f}%" if total_entities_tested else "not measurable"
    lines.append(f"| Direction accuracy | {accuracy_text} |")
    lines.append(f"| Pairs excluded (synthetic prices only) | {excluded_pairs} |")
    lines.append(f"| Graph nodes | {G.number_of_nodes()} |")
    lines.append(f"| Graph edges | {G.number_of_edges()} |")
    lines.append(f"")

    if unscored_events:
        lines.append("## Events Not Scored")
        lines.append("")
        lines.extend(f"- {name}" for name in unscored_events)
        lines.append("")

    lines.append(f"## Per-Event Breakdown")
    lines.append(f"")

    for event_id in sorted(results_df['event_id'].unique()):
        event_data = results_df[results_df['event_id'] == event_id]
        event_name = event_data['event_name'].iloc[0]
        expected_dir = event_data['expected_direction'].iloc[0]
        matches = event_data['direction_match'].sum()
        total = len(event_data)
        event_acc = matches / total * 100 if total > 0 else 0

        lines.append(f"### {event_id}: {event_name}")
        lines.append(f"")
        lines.append(f"- **Expected direction**: {expected_dir}")
        lines.append(f"- **Entities tested**: {total}")
        lines.append(f"- **Direction matches**: {matches}/{total} ({event_acc:.1f}%)")
        lines.append(f"")

        lines.append(f"| Entity | Depth | Prop. Score | Post-Return | Expected | Match |")
        lines.append(f"|--------|-------|-------------|-------------|----------|-------|")

        for _, row in event_data.sort_values('propagation_score', ascending=False).iterrows():
            match_symbol = '[OK]' if row['direction_match'] else '[NO]'
            lines.append(
                f"| {row['entity']} | {row['depth']} | "
                f"{row['propagation_score']:.4f} | "
                f"{row['post_event_return']:+.2f}% | "
                f"{row['expected_direction']} | {match_symbol} |"
            )
        lines.append(f"")

    # Overall performance
    lines.append(f"## Overall Performance")
    lines.append(f"")
    lines.append(f"### Direction Accuracy by Event")
    lines.append(f"")
    lines.append(f"| Event | Accuracy | Avg Prop. Score | Avg Post-Return |")
    lines.append(f"|-------|----------|-----------------|-----------------|")

    for event_id in sorted(results_df['event_id'].unique()):
        event_data = results_df[results_df['event_id'] == event_id]
        event_name = event_data['event_name'].iloc[0]
        matches = event_data['direction_match'].sum()
        total = len(event_data)
        event_acc = matches / total * 100 if total > 0 else 0
        avg_score = event_data['propagation_score'].mean()
        avg_return = event_data['post_event_return'].mean()

        lines.append(
            f"| {event_name} | {event_acc:.1f}% | "
            f"{avg_score:.4f} | {avg_return:+.2f}% |"
        )
    lines.append(f"")

    # Top performing entities
    lines.append(f"### Best Predicted Entities")
    lines.append(f"")
    entity_accuracy = results_df.groupby('entity')['direction_match'].agg(['sum', 'count'])
    entity_accuracy['accuracy'] = entity_accuracy['sum'] / entity_accuracy['count'] * 100
    entity_accuracy = entity_accuracy.sort_values('accuracy', ascending=False)

    lines.append(f"| Entity | Correct | Total | Accuracy |")
    lines.append(f"|--------|---------|-------|----------|")
    for entity, row in entity_accuracy.iterrows():
        lines.append(f"| {entity} | {int(row['sum'])} | {int(row['count'])} | {row['accuracy']:.1f}% |")
    lines.append(f"")

    # Methodology
    lines.append(f"## Methodology")
    lines.append(f"")
    lines.append(f"1. **Propagation**: BFS traversal from the event's source entity through the knowledge graph, ")
    lines.append(f"   with propagation scores computed as the product of edge weights. ")
    lines.append(f"   Deeper paths (2+ hops) have lower scores.")
    lines.append("2. **Relationship multipliers**: ")
    for name, multiplier in RELATIONSHIP_MULTIPLIERS.items():
        lines.append(f"   - {name}: {multiplier:.2f}")
    lines.append(f"3. **Event window**: ±{HISTORICAL_EVENTS[0]['window_days']} trading days around the event date.")
    lines.append(f"4. **Direction match**: Post-event return > 0.5% for positive events, ")
    lines.append(f"   < -0.5% for negative events.")
    lines.append(f"5. **No look-ahead**: Edges with date_confirmed on or after the event date are not traversed.")
    lines.append(f"")

    # Limitations
    lines.append(f"## Limitations")
    lines.append(f"")
    lines.append("- **Missing price history**: Synthetic prices are excluded. Entities without real "
                 "price data are not scored.")
    lines.append(f"- **Small graph**: {G.number_of_nodes()} nodes and {G.number_of_edges()} edges "
                 "limit the propagation depth and breadth.")
    lines.append(f"- **Simplified relationships**: Real economic relationships are more nuanced than single-type edges.")
    lines.append(f"")
    lines.append(f"---")
    lines.append(f"*Report generated by Kenya Economic Knowledge Graph Backtest Engine*")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return report_path


if __name__ == '__main__':
    main()