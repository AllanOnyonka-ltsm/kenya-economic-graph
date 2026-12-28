"""Graph loading, historical events, price loading and propagation shared by the evaluators."""

import json
import os
from datetime import date

import networkx as nx
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

RELATIONSHIP_MULTIPLIERS = {
    'supplier/customer': 0.85,
    'parent/subsidiary': 0.90,
    'competitor': 0.70,
    'partner': 0.60,
    'regulator/regulated': 0.75,
    'investor/investee': 0.65,
    'distributor': 0.80,
    'default': 0.50,
}

UNPRICED_ENTITY_TYPES = {'regulator', 'government_agency', 'cooperative', 'product'}

HISTORICAL_EVENTS = [
    {
        "event_id": "EVT-HIST-001",
        "name": "CBK Rate Hike 2023",
        "date": "2023-03-29",
        "description": "Central Bank of Kenya raised base lending rate by 75bps to 9.50% to combat inflation",
        "source_entity": "CBK",
        "affected_sectors": ["banking"],
        "expected_direction": "negative",
        "window_days": 5,
        "max_depth": 2,
        "confidence_threshold": 0.5,
    },
    {
        "event_id": "EVT-HIST-002",
        "name": "Kenya 2022 General Election",
        "date": "2022-08-09",
        "description": "Kenya held general elections; market uncertainty typically spikes before and rallies after",
        "source_entity": "CBK",
        "affected_sectors": ["banking", "telecom", "energy", "consumer_goods"],
        "expected_direction": "negative",
        "window_days": 5,
        "max_depth": 1,
        "confidence_threshold": 0.4,
    },
    {
        "event_id": "EVT-HIST-003",
        "name": "COVID-19 First Lockdown",
        "date": "2020-03-15",
        "description": "Kenya confirmed first COVID-19 case and implemented lockdown measures",
        "source_entity": "CBK",
        "affected_sectors": ["banking", "telecom", "energy", "consumer_goods", "agriculture"],
        "expected_direction": "negative",
        "window_days": 5,
        "max_depth": 2,
        "confidence_threshold": 0.3,
    },
    {
        "event_id": "EVT-HIST-004",
        "name": "Fuel Price Spike 2023",
        "date": "2023-09-14",
        "description": "Energy Regulatory Commission announced 16% fuel price increase due to global oil prices and FX pressure",
        "source_entity": "Energy_Regulatory_Commission",
        "affected_sectors": ["energy", "telecom", "consumer_goods", "agriculture"],
        "expected_direction": "negative",
        "window_days": 5,
        "max_depth": 2,
        "confidence_threshold": 0.5,
    },
    {
        "event_id": "EVT-HIST-005",
        "name": "Safaricom M-Pesa Expansion 2024",
        "date": "2024-07-01",
        "description": "Safaricom announced major M-Pesa expansion into Ethiopia and new mobile lending products",
        "source_entity": "Safaricom",
        "affected_sectors": ["telecom", "fintech", "banking"],
        "expected_direction": "positive",
        "window_days": 5,
        "max_depth": 2,
        "confidence_threshold": 0.4,
    },
]


def load_seed_graph():
    with open(os.path.join(DATA_DIR, 'seed_graph.json'), 'r', encoding='utf-8') as f:
        data = json.load(f)

    G = nx.DiGraph()
    for node in data['nodes']:
        G.add_node(node['id'], **{k: v for k, v in node.items() if k != 'id'})
    for edge in data['edges']:
        attrs = {k: v for k, v in edge.items() if k not in ('source', 'target')}
        G.add_edge(edge['source'], edge['target'], **attrs)
    return G


def split_synthetic(df):
    """Return the real rows and the names of entities that only have synthetic rows."""
    real = df[df['data_source'] != 'synthetic']
    return real, set(df['entity_name']) - set(real['entity_name'])


def load_price_data():
    """Return (real_prices, synthetic_only_entities)."""
    path = os.path.join(DATA_DIR, 'price_data.parquet')
    if not os.path.exists(path):
        raise SystemExit(f"ERROR: Price data not found at {path}. Run src/data_fetcher.py first.")
    return split_synthetic(pd.read_parquet(path))


def is_priceable(G, entity):
    return G.nodes[entity].get('type') not in UNPRICED_ENTITY_TYPES


def bfs_propagate(G, source_entity, event_date, max_depth=2, confidence_threshold=0.0):
    """Propagate from source_entity over edges confirmed before event_date.

    Returns dicts with entity, depth, propagation_score and path, highest score first.
    """
    cutoff = date.fromisoformat(event_date)
    visited = {source_entity: (0, 1.0, [source_entity])}
    queue = [(source_entity, 0, 1.0, [source_entity])]

    while queue:
        current, depth, score, path = queue.pop(0)
        if depth >= max_depth:
            continue

        for neighbor in G.neighbors(current):
            edge = G.get_edge_data(current, neighbor)
            if date.fromisoformat(edge['date_confirmed']) >= cutoff:
                continue

            multiplier = RELATIONSHIP_MULTIPLIERS.get(
                edge.get('relationship_type'), RELATIONSHIP_MULTIPLIERS['default'])
            new_score = score * multiplier
            if new_score < confidence_threshold:
                continue

            if neighbor not in visited or visited[neighbor][1] < new_score:
                new_path = path + [neighbor]
                visited[neighbor] = (depth + 1, new_score, new_path)
                queue.append((neighbor, depth + 1, new_score, new_path))

    results = [
        {
            'entity': entity,
            'depth': depth,
            'propagation_score': round(score, 4),
            'path': ' -> '.join(path),
        }
        for entity, (depth, score, path) in visited.items()
        if entity != source_entity
    ]
    results.sort(key=lambda x: x['propagation_score'], reverse=True)
    return results
