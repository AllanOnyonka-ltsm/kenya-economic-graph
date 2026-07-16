"""
News Expansion Agent for Kenyan Economic Knowledge Graph.

Simulates a rules-based "news expansion agent" that reads the seed graph,
defines simulated news events, and uses pattern matching to find potentially
affected downstream entities. Adds temporary edges with confidence scores.

Outputs: data/augmented_graph.json, data/augmented_graph.gexf
"""

import os
import json
import networkx as nx
from datetime import datetime


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')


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

    print(f"Loaded seed graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def define_simulated_events():
    """Define 5-7 simulated news events as structured dicts."""
    events = [
        {
            "event_id": "EVT-2024-001",
            "source": "Business Daily Africa",
            "date": "2024-09-15",
            "entity": "Safaricom",
            "type": "regulatory_fine",
            "description": "Communications Authority fines Safaricom KES 50M for network quality violations",
            "affected_sectors": ["telecom"],
            "severity": "medium",
        },
        {
            "event_id": "EVT-2024-002",
            "source": "Bloomberg",
            "date": "2024-10-02",
            "entity": "CBK",
            "type": "monetary_policy",
            "description": "Central Bank of Kenya cuts base lending rate by 50bps to 12.00%",
            "affected_sectors": ["banking"],
            "severity": "high",
        },
        {
            "event_id": "EVT-2024-003",
            "source": "Nation Africa",
            "date": "2024-08-20",
            "entity": "KenGen",
            "type": "operational_disruption",
            "description": "KenGen reports lower hydro output due to drought conditions at Masinga Dam",
            "affected_sectors": ["energy"],
            "severity": "medium",
        },
        {
            "event_id": "EVT-2024-004",
            "source": "NSE News",
            "date": "2024-11-01",
            "entity": "Equity_Bank",
            "type": "earnings_surprise",
            "description": "Equity Bank reports Q3 profit up 15% YoY, beating analyst estimates",
            "affected_sectors": ["banking"],
            "severity": "high",
        },
        {
            "event_id": "EVT-2024-005",
            "source": "Standard Media",
            "date": "2024-07-10",
            "entity": "EABL",
            "type": "regulatory_change",
            "description": "New excise tax on alcoholic beverages increases costs for EABL",
            "affected_sectors": ["consumer_goods"],
            "severity": "medium",
        },
        {
            "event_id": "EVT-2024-006",
            "source": "Business Daily Africa",
            "date": "2024-12-05",
            "entity": "NCPB",
            "type": "policy_announcement",
            "description": "Government announces KES 12B fertilizer subsidy program through NCPB",
            "affected_sectors": ["agriculture"],
            "severity": "high",
        },
        {
            "event_id": "EVT-2024-007",
            "source": "Reuters",
            "date": "2024-09-25",
            "entity": "Kenya_Power",
            "type": "price_hike",
            "description": "Kenya Power announces 15% electricity tariff increase effective October",
            "affected_sectors": ["energy"],
            "severity": "high",
        },
    ]
    return events


def get_entity_sector(G, entity_name):
    """Get the sector of an entity from the graph."""
    if entity_name in G.nodes:
        return G.nodes[entity_name].get('sector', '')
    return ''


def find_affected_entities(G, event):
    """Use pattern matching to find entities affected by an event.

    Rules:
    1. Direct entity: the event's target entity itself
    2. Same sector: all entities in the same sector (weaker confidence)
    3. Direct neighbors: entities connected by edges to the event entity
    4. Propagated: neighbors of neighbors (2-hop, lower confidence)
    """
    affected = []
    event_entity = event['entity']
    event_sectors = event.get('affected_sectors', [])
    event_type = event['type']
    event_severity = event['severity']

    # Rule 1: The event entity itself (highest confidence)
    if event_entity in G.nodes:
        affected.append({
            'entity': event_entity,
            'confidence': 0.95,
            'propagation_type': 'direct',
            'reason': f'Directly affected by {event_type} event',
        })

    # Rule 2: Direct neighbors of the event entity (high confidence)
    if event_entity in G.nodes:
        for neighbor in G.neighbors(event_entity):
            if neighbor != event_entity:
                edge_data = G.get_edge_data(event_entity, neighbor)
                rel_type = edge_data.get('relationship_type', '') if edge_data else ''
                confidence = 0.85 if rel_type in ('supplier/customer', 'parent/subsidiary') else 0.75
                affected.append({
                    'entity': neighbor,
                    'confidence': confidence,
                    'propagation_type': f'direct_{rel_type}' if rel_type else 'direct_neighbor',
                    'reason': f'Directly connected to {event_entity} via {rel_type}',
                })

    # Rule 3: Same sector entities (medium confidence, only for relevant sectors)
    for node, attrs in G.nodes(data=True):
        node_sector = attrs.get('sector', '')
        if node != event_entity and node_sector in event_sectors:
            # Check if already added via direct neighbor rule
            if not any(a['entity'] == node for a in affected):
                affected.append({
                    'entity': node,
                    'confidence': 0.55,
                    'propagation_type': 'same_sector',
                    'reason': f'Same sector ({node_sector}) as event impacting {event_entity}',
                })

    # Rule 4: 2-hop propagation (lower confidence)
    if event_entity in G.nodes:
        direct_neighbors = set(G.neighbors(event_entity))
        two_hop = set()
        for n in direct_neighbors:
            for nn in G.neighbors(n):
                if nn != event_entity and nn not in direct_neighbors:
                    two_hop.add(nn)

        for node in two_hop:
            if not any(a['entity'] == node for a in affected):
                affected.append({
                    'entity': node,
                    'confidence': 0.35,
                    'propagation_type': 'two_hop',
                    'reason': f'Two hops from {event_entity} via intermediate entities',
                })

    # Adjust confidence based on severity
    for a in affected:
        if event_severity == 'high':
            a['confidence'] = min(1.0, a['confidence'] * 1.1)
        elif event_severity == 'low':
            a['confidence'] = a['confidence'] * 0.8
        a['confidence'] = round(a['confidence'], 2)

    return affected


def main():
    """Main expansion agent routine."""
    print("=" * 60)
    print("Kenya Economic Knowledge Graph - News Expansion Agent")
    print("=" * 60)

    # Load seed graph
    G = load_seed_graph()

    # Define simulated events
    events = define_simulated_events()
    print(f"\nDefined {len(events)} simulated news events:")
    for evt in events:
        print(f"  {evt['event_id']}: {evt['type']} affecting {evt['entity']} ({evt['date']})")

    # Process each event
    all_new_edges = []
    edge_counter = 0

    for event in events:
        affected = find_affected_entities(G, event)
        print(f"\n--- {event['event_id']}: {event['description'][:60]}...")

        for a in affected:
            edge_counter += 1
            edge_id = f"EVT-EDGE-{edge_counter:04d}"
            new_edge = {
                'source': event['entity'],
                'target': a['entity'],
                'event_id': event['event_id'],
                'propagation_type': a['propagation_type'],
                'confidence': a['confidence'],
                'date': event['date'],
                'relationship_type': f'event_propagation_{a["propagation_type"]}',
                'description': a['reason'],
            }
            all_new_edges.append(new_edge)
            print(f"  {edge_id}: {event['entity']} -> {a['entity']} "
                  f"[conf={a['confidence']:.2f}, type={a['propagation_type']}]")

    # Build augmented graph
    G_aug = G.copy()
    for edge in all_new_edges:
        attrs = {k: v for k, v in edge.items() if k not in ('source', 'target')}
        G_aug.add_edge(edge['source'], edge['target'], **attrs)

    print(f"\n{'='*60}")
    print(f"Augmentation Summary:")
    print(f"  Original edges: {G.number_of_edges()}")
    print(f"  New event edges: {len(all_new_edges)}")
    print(f"  Total edges in augmented graph: {G_aug.number_of_edges()}")
    print(f"  Total nodes: {G_aug.number_of_nodes()}")

    # Save augmented graph as JSON
    json_path = os.path.join(DATA_DIR, 'augmented_graph.json')
    serializable = {
        'directed': True,
        'nodes': [
            {'id': n, **{k: v for k, v in attrs.items()}}
            for n, attrs in G_aug.nodes(data=True)
        ],
        'edges': [
            {'source': u, 'target': v, **{k: v for k, v in attrs.items()}}
            for u, v, attrs in G_aug.edges(data=True)
        ],
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"Saved augmented graph JSON to {json_path}")

    # Save as GEXF (sanitize None values)
    gexf_path = os.path.join(DATA_DIR, 'augmented_graph.gexf')
    G_gexf = G_aug.copy()
    for node in G_gexf.nodes():
        for key in list(G_gexf.nodes[node].keys()):
            if G_gexf.nodes[node][key] is None:
                G_gexf.nodes[node][key] = ''
    for _, _, attrs in G_gexf.edges(data=True):
        for key in list(attrs.keys()):
            if attrs[key] is None:
                attrs[key] = ''
    nx.write_gexf(G_gexf, gexf_path, encoding='utf-8')
    print(f"Saved augmented graph GEXF to {gexf_path}")

    print(f"{'='*60}")
    return G_aug, all_new_edges


if __name__ == '__main__':
    main()