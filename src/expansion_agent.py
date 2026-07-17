"""
News Expansion Agent for Kenyan Economic Knowledge Graph.

Uses real RSS feeds from Kenyan business news sources to discover
new entity relationships and economic events. Falls back to
simulated events if RSS feeds are unavailable.

Sources:
  - Business Daily Africa RSS
  - The Standard (Kenya)
  - Nation Africa
  - Reuters Africa

Outputs: data/augmented_graph.json, data/augmented_graph.gexf,
         data/candidate_edges.json, data/news_events.json
"""

import os
import re
import json
import warnings
from datetime import datetime

import networkx as nx

warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

# RSS feeds for Kenyan business news
RSS_FEEDS = {
    'Business Daily Africa': 'https://www.businessdailyafrica.com/rss',
    'Nation Africa': 'https://nation.africa/kenya/rss',
    'The Standard': 'https://www.standardmedia.co.ke/rss/business.php',
    'Reuters Africa': 'https://www.reuters.com/rssFeed/worldNews',
    'AllAfrica Kenya': 'https://allafrica.com/tools/headlines/rdf/kenya/headlines.rdf',
}

# Entity keywords for matching headlines to graph entities
ENTITY_KEYWORDS = {
    'Safaricom': ['safaricom', 'scom', 'mpesa', 'm-pesa', 'mobile money'],
    'KCB': ['kcb', 'kcb group', 'kcb bank'],
    'Equity_Bank': ['equity bank', 'equity group', 'equity holdings'],
    'Absa_Kenya': ['absa kenya', 'absa bank', 'barclays kenya'],
    'BAT_Kenya': ['bat kenya', 'british american tobacco kenya'],
    'EABL': ['eabl', 'east african breweries', 'tusker', 'kenya breweries'],
    'KenGen': ['kengen', 'kenya electricity generating'],
    'Kenya_Power': ['kenya power', 'kplc', 'kenya power and lighting'],
    'Cooperative_Bank': ['co-operative bank', 'cooperative bank', 'co-op bank'],
    'NCBA': ['ncba', 'ncba bank', 'ncba group'],
    'NCPB': ['ncpb', 'national cereals', 'strategic grain'],
    'CBK': ['central bank of kenya', 'cbk', 'monetary policy committee',
            'mpc', 'base lending rate', 'interest rate'],
    'Energy_Regulatory_Commission': [
        'epra', 'energy regulatory', 'fuel prices', 'electricity tariff',
        'energy commission'
    ],
    'M-Pesa': ['mpesa', 'm-pesa', 'mobile money', 'fuliza'],
    'Airtel_Kenya': ['airtel kenya', 'airtel networks'],
    'Telkom_Kenya': ['telkom kenya'],
    'Yara_East_Africa': ['yara', 'fertilizer', 'fertiliser'],
    'Farmers': ['smallholder', 'farmers', 'agriculture sector',
                'crop prices', 'maize prices', 'tea prices', 'coffee prices'],
    'British_American_Tobacco_LSE': ['bat plc', 'british american tobacco'],
    'Standard_Chartered_UK': ['standard chartered', 'stanchart'],
    'Diageo_LSE': ['diageo'],
    'Vodafone_LSE': ['vodafone'],
}

# Event type patterns
EVENT_TYPE_PATTERNS = {
    'monetary_policy': [
        r'interest rate', r'base.?rate', r'mpc', r'monetary policy',
        r'cbk.?rate', r'lending rate', r'cut.?rate', r'hike.?rate',
        r'rate.?cut', r'rate.?hike',
    ],
    'earnings': [
        r'profit', r'revenue', r'earnings', r'financial results',
        r'annual report', r'dividend', r'half.?year', r'quarterly',
    ],
    'regulatory': [
        r'regulat', r'fine', r'penalt', r'license', r'compliance',
        r'new.?rules', r'legislation', r'policy.?change',
    ],
    'market_event': [
        r'ipo', r'listing', r'delist', r'merger', r'acquisition',
        r'takeover', r'share.?buy', r'rights.?issue',
    ],
    'crisis': [
        r'crisis', r'scandal', r'fraud', r'default', r'bankrupt',
        r'collapse', r'crash', r'pandemic', r'lockdown',
    ],
    'expansion': [
        r'expand', r'launch', r'new.?market', r'partner', r'invest',
        r'growth', r'milestone', r'record', r'innovati',
    ],
    'price_change': [
        r'price.?increase', r'price.?hike', r'tariff', r'cost.?increase',
        r'fuel.?price', r'electricity.?price',
    ],
}


def fetch_rss_feeds():
    """Fetch and parse RSS feeds from Kenyan news sources.

    Returns list of article dicts with: title, link, source, published, summary
    """
    articles = []

    try:
        import feedparser
    except ImportError:
        print("  [WARNING] feedparser not installed — using simulated events")
        return articles

    for source_name, feed_url in RSS_FEEDS.items():
        try:
            feed = feedparser.parse(feed_url)
            if feed.bozo and not feed.entries:
                print(f"  [RSS ERROR] {source_name}: feed parse error")
                continue

            count = 0
            for entry in feed.entries[:50]:  # limit to 50 per source
                article = {
                    'title': entry.get('title', ''),
                    'link': entry.get('link', ''),
                    'source': source_name,
                    'published': entry.get('published', ''),
                    'summary': entry.get('summary', '')[:500],
                }
                articles.append(article)
                count += 1

            print(f"  [RSS] {source_name}: {count} articles")

        except Exception as e:
            print(f"  [RSS ERROR] {source_name}: {e}")

    return articles


def extract_entities_from_text(text):
    """Extract known entities from text using keyword matching.

    Returns list of (entity_name, match_count) tuples.
    """
    text_lower = text.lower()
    matches = []

    for entity, keywords in ENTITY_KEYWORDS.items():
        count = 0
        for kw in keywords:
            if kw.lower() in text_lower:
                count += 1
        if count > 0:
            matches.append((entity, count))

    return sorted(matches, key=lambda x: x[1], reverse=True)


def classify_event_type(text):
    """Classify the type of economic event from text."""
    text_lower = text.lower()
    scores = {}

    for event_type, patterns in EVENT_TYPE_PATTERNS.items():
        score = 0
        for pattern in patterns:
            if re.search(pattern, text_lower):
                score += 1
        if score > 0:
            scores[event_type] = score

    if scores:
        return max(scores, key=scores.get)
    return 'general'


def compute_confidence(article, entities_found):
    """Compute confidence score for extracted relationships.

    0.9+ = explicit relationship language
    0.6-0.8 = co-occurrence + context
    0.3-0.5 = mere co-occurrence
    <0.3 = discard
    """
    text = (article.get('title', '') + ' ' +
            article.get('summary', '')).lower()

    # Check for explicit relationship language
    explicit_patterns = [
        r'acquired', r'partnered with', r'invested in',
        r'merged with', r'subsidiary of', r'supplies to',
        r'regulates', r'fined', r'approved', r'announced',
    ]

    explicit_count = sum(
        1 for p in explicit_patterns if re.search(p, text)
    )

    if explicit_count >= 2 and len(entities_found) >= 2:
        return 0.92
    elif explicit_count >= 1 and len(entities_found) >= 2:
        return 0.78
    elif len(entities_found) >= 2:
        return 0.55
    elif len(entities_found) == 1:
        return 0.35
    return 0.20


def process_articles_to_events(articles, G):
    """Process RSS articles into structured events and candidate edges.

    Returns (events, candidate_edges) tuple.
    """
    events = []
    candidate_edges = []

    for article in articles:
        full_text = article['title'] + ' ' + article.get('summary', '')
        entities = extract_entities_from_text(full_text)

        if not entities:
            continue

        event_type = classify_event_type(full_text)
        primary_entity = entities[0][0]
        confidence = compute_confidence(article, entities)

        # Discard low-confidence
        if confidence < 0.3:
            continue

        event = {
            'event_id': f"RSS-{len(events)+1:04d}",
            'source': article['source'],
            'date': article.get('published', datetime.now().isoformat()),
            'entity': primary_entity,
            'type': event_type,
            'description': article['title'][:200],
            'url': article.get('link', ''),
            'entities_found': [e[0] for e in entities],
            'confidence': confidence,
        }
        events.append(event)

        # Create candidate edges between co-occurring entities
        for i, (entity_a, _) in enumerate(entities):
            for entity_b, _ in entities[i+1:]:
                if entity_a != entity_b:
                    edge = {
                        'source': entity_a,
                        'target': entity_b,
                        'event_id': event['event_id'],
                        'confidence': confidence,
                        'relationship_type': f'news_cooccurrence_{event_type}',
                        'description': article['title'][:200],
                        'url': article.get('link', ''),
                        'date': article.get('published', ''),
                        'status': 'pending_review'
                            if confidence < 0.6 else 'auto_approved',
                    }
                    candidate_edges.append(edge)

    return events, candidate_edges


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
        attrs = {k: v for k, v in edge.items()
                 if k not in ('source', 'target')}
        G.add_edge(edge['source'], edge['target'], **attrs)

    print(f"Loaded seed graph: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges")
    return G


def define_simulated_events():
    """Fallback: simulated events if RSS feeds fail."""
    events = [
        {
            "event_id": "EVT-SIM-001",
            "source": "Business Daily Africa (simulated)",
            "date": "2024-09-15",
            "entity": "Safaricom",
            "type": "regulatory_fine",
            "description": "Communications Authority fines Safaricom "
                           "KES 50M for network quality violations",
            "entities_found": ["Safaricom", "CBK"],
            "confidence": 0.85,
        },
        {
            "event_id": "EVT-SIM-002",
            "source": "Bloomberg (simulated)",
            "date": "2024-10-02",
            "entity": "CBK",
            "type": "monetary_policy",
            "description": "Central Bank of Kenya cuts base lending rate "
                           "by 50bps to 12.00%",
            "entities_found": ["CBK", "KCB", "Equity_Bank", "Absa_Kenya"],
            "confidence": 0.92,
        },
        {
            "event_id": "EVT-SIM-003",
            "source": "Nation Africa (simulated)",
            "date": "2024-08-20",
            "entity": "KenGen",
            "type": "crisis",
            "description": "KenGen reports lower hydro output due to "
                           "drought conditions at Masinga Dam",
            "entities_found": ["KenGen", "Kenya_Power"],
            "confidence": 0.80,
        },
        {
            "event_id": "EVT-SIM-004",
            "source": "NSE News (simulated)",
            "date": "2024-11-01",
            "entity": "Equity_Bank",
            "type": "earnings",
            "description": "Equity Bank reports Q3 profit up 15% YoY, "
                           "beating analyst estimates",
            "entities_found": ["Equity_Bank", "KCB", "NCBA"],
            "confidence": 0.88,
        },
        {
            "event_id": "EVT-SIM-005",
            "source": "Standard Media (simulated)",
            "date": "2024-07-10",
            "entity": "EABL",
            "type": "regulatory",
            "description": "New excise tax on alcoholic beverages "
                           "increases costs for EABL",
            "entities_found": ["EABL", "BAT_Kenya"],
            "confidence": 0.75,
        },
        {
            "event_id": "EVT-SIM-006",
            "source": "Business Daily Africa (simulated)",
            "date": "2024-12-05",
            "entity": "NCPB",
            "type": "expansion",
            "description": "Government announces KES 12B fertilizer "
                           "subsidy program through NCPB",
            "entities_found": ["NCPB", "Yara_East_Africa", "Farmers"],
            "confidence": 0.90,
        },
        {
            "event_id": "EVT-SIM-007",
            "source": "Reuters (simulated)",
            "date": "2024-09-25",
            "entity": "Kenya_Power",
            "type": "price_change",
            "description": "Kenya Power announces 15% electricity "
                           "tariff increase effective October",
            "entities_found": [
                "Kenya_Power", "Energy_Regulatory_Commission", "KenGen"
            ],
            "confidence": 0.87,
        },
    ]
    return events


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

    # Rule 1: The event entity itself
    if event_entity in G.nodes:
        affected.append({
            'entity': event_entity,
            'confidence': 0.95,
            'propagation_type': 'direct',
            'reason': f"Directly affected by {event['type']} event",
        })

    # Rule 2: Entities co-occurring in the same article
    for co_entity in event.get('entities_found', []):
        if co_entity != event_entity and co_entity in G.nodes:
            if not any(a['entity'] == co_entity for a in affected):
                affected.append({
                    'entity': co_entity,
                    'confidence': event.get('confidence', 0.7),
                    'propagation_type': 'co_occurrence',
                    'reason': f"Co-mentioned with {event_entity} in news",
                })

    # Rule 3: Direct neighbors in the graph
    if event_entity in G.nodes:
        for neighbor in G.neighbors(event_entity):
            if not any(a['entity'] == neighbor for a in affected):
                edge_data = G.get_edge_data(event_entity, neighbor)
                rel_type = edge_data.get('relationship_type', '') \
                    if edge_data else ''
                confidence = 0.85 if rel_type in (
                    'supplier/customer', 'parent/subsidiary'
                ) else 0.70
                affected.append({
                    'entity': neighbor,
                    'confidence': confidence,
                    'propagation_type': f'graph_{rel_type}',
                    'reason': f"Connected to {event_entity} via {rel_type}",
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
                    'reason': f"Two hops from {event_entity}",
                })

    return affected


def main():
    """Main expansion agent routine."""
    print("=" * 60)
    print("Kenya Economic Knowledge Graph - News Expansion Agent")
    print("=" * 60)

    # Load seed graph
    G = load_seed_graph()

    # Fetch real news
    print("\n--- Fetching Real News (RSS Feeds) ---")
    articles = fetch_rss_feeds()

    if articles:
        print(f"\nTotal articles fetched: {len(articles)}")
        events, candidate_edges = process_articles_to_events(articles, G)
        print(f"Events extracted: {len(events)}")
        print(f"Candidate edges: {len(candidate_edges)}")
        data_mode = "real_rss"
    else:
        print("\nNo RSS articles available — using simulated events")
        events = define_simulated_events()
        candidate_edges = []
        data_mode = "simulated"

    # Save events
    events_path = os.path.join(DATA_DIR, 'news_events.json')
    with open(events_path, 'w', encoding='utf-8') as f:
        json.dump({
            'data_mode': data_mode,
            'total_events': len(events),
            'generated_at': datetime.now().isoformat(),
            'events': events,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved news events to {events_path}")

    # Save candidate edges
    if candidate_edges:
        edges_path = os.path.join(DATA_DIR, 'candidate_edges.json')
        with open(edges_path, 'w', encoding='utf-8') as f:
            json.dump(candidate_edges, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(candidate_edges)} candidate edges "
              f"to {edges_path}")

    # Process events through the graph
    all_new_edges = []
    edge_counter = 0

    for event in events:
        affected = find_affected_entities(G, event)
        print(f"\n  {event['event_id']}: {event['description'][:60]}...")

        for a in affected:
            edge_counter += 1
            new_edge = {
                'source': event['entity'],
                'target': a['entity'],
                'event_id': event['event_id'],
                'propagation_type': a['propagation_type'],
                'confidence': a['confidence'],
                'date': event.get('date', ''),
                'relationship_type':
                    f"event_propagation_{a['propagation_type']}",
                'description': a['reason'],
            }
            all_new_edges.append(new_edge)

    # Build augmented graph
    G_aug = G.copy()
    for edge in all_new_edges:
        if edge['confidence'] >= 0.6:  # only add high-confidence edges
            attrs = {k: v for k, v in edge.items()
                     if k not in ('source', 'target')}
            G_aug.add_edge(edge['source'], edge['target'], **attrs)

    print(f"\n{'='*60}")
    print(f"Augmentation Summary:")
    print(f"  Data mode: {data_mode}")
    print(f"  Original edges: {G.number_of_edges()}")
    print(f"  New event edges (≥0.6 conf): "
          f"{sum(1 for e in all_new_edges if e['confidence'] >= 0.6)}")
    print(f"  Total edges in augmented graph: {G_aug.number_of_edges()}")
    print(f"  Total nodes: {G_aug.number_of_nodes()}")

    # Save augmented graph as JSON
    json_path = os.path.join(DATA_DIR, 'augmented_graph.json')
    serializable = {
        'directed': True,
        'data_mode': data_mode,
        'generated_at': datetime.now().isoformat(),
        'nodes': [
            {'id': n, **{k: v for k, v in attrs.items()}}
            for n, attrs in G_aug.nodes(data=True)
        ],
        'edges': [
            {'source': u, 'target': v, **{k: val for k, val in attrs.items()}}
            for u, v, attrs in G_aug.edges(data=True)
        ],
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"Saved augmented graph JSON to {json_path}")

    # Save as GEXF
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
            elif not isinstance(attrs[key], (str, int, float, bool)):
                attrs[key] = str(attrs[key])
    nx.write_gexf(G_gexf, gexf_path, encoding='utf-8')
    print(f"Saved augmented graph GEXF to {gexf_path}")

    print(f"{'='*60}")
    return G_aug, all_new_edges


if __name__ == '__main__':
    main()