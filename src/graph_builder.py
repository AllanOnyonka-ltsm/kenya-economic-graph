"""
Seed Graph Construction for Kenyan Economic Knowledge Graph.

Builds a NetworkX graph with ~20 hand-curated relationships between
Kenyan economic entities (NSE-listed companies, banks, agriculture,
telecom, and LSE bridge nodes).

Outputs: data/seed_graph.json, data/seed_graph.gexf
"""

import os
import json
import networkx as nx
from datetime import datetime


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_seed_graph() -> nx.DiGraph:
    """Build the seed knowledge graph with curated entity relationships."""
    G = nx.DiGraph()

    # ── Define entities ──────────────────────────────────────────────────
    entities = {
        # NSE-listed companies
        "Safaricom": {
            "type": "company",
            "sector": "telecom",
            "ticker": "SCOM.NR",
            "description": "Largest telecom operator in Kenya, M-Pesa mobile money",
        },
        "KCB": {
            "type": "company",
            "sector": "banking",
            "ticker": "KCB.NR",
            "description": "KCB Group, one of Kenya's largest banks",
        },
        "Equity_Bank": {
            "type": "company",
            "sector": "banking",
            "ticker": "EQTY.NR",
            "description": "Equity Bank Kenya, major commercial bank",
        },
        "Absa_Kenya": {
            "type": "company",
            "sector": "banking",
            "ticker": "ABSA.NR",
            "description": "Absa Bank Kenya (formerly Barclays Kenya)",
        },
        "BAT_Kenya": {
            "type": "company",
            "sector": "consumer_goods",
            "ticker": "BAT.NR",
            "description": "British American Tobacco Kenya",
        },
        "EABL": {
            "type": "company",
            "sector": "consumer_goods",
            "ticker": "EABL.NR",
            "description": "East African Breweries Limited",
        },
        "KenGen": {
            "type": "company",
            "sector": "energy",
            "ticker": "KEGN.NR",
            "description": "Kenya Electricity Generating Company (~60% of grid power)",
        },
        "Kenya_Power": {
            "type": "company",
            "sector": "energy",
            "ticker": "KPLC.NR",
            "description": "Kenya Power & Lighting Company (electricity distributor)",
        },
        "Cooperative_Bank": {
            "type": "company",
            "sector": "banking",
            "ticker": "COOP.NR",
            "description": "Co-operative Bank of Kenya",
        },
        "NCBA": {
            "type": "company",
            "sector": "banking",
            "ticker": "NCBA.NR",
            "description": "NCBA Bank Kenya (merged NIC-CBA)",
        },
        # Non-listed / agricultural
        "NCPB": {
            "type": "government_agency",
            "sector": "agriculture",
            "ticker": None,
            "description": "National Cereals and Produce Board — strategic grain reserve",
        },
        "Yara_East_Africa": {
            "type": "company",
            "sector": "agriculture",
            "ticker": None,
            "description": "Yara East Africa — fertilizer supplier",
        },
        "Farmers": {
            "type": "cooperative",
            "sector": "agriculture",
            "ticker": None,
            "description": "Kenyan smallholder farmers (aggregated)",
        },
        # Telecom
        "Airtel_Kenya": {
            "type": "company",
            "sector": "telecom",
            "ticker": None,
            "description": "Airtel Networks Kenya — second-largest mobile operator",
        },
        "Telkom_Kenya": {
            "type": "company",
            "sector": "telecom",
            "ticker": None,
            "description": "Telkom Kenya — fixed-line and mobile operator",
        },
        "M-Pesa": {
            "type": "product",
            "sector": "fintech",
            "ticker": None,
            "description": "Safaricom's mobile money platform",
        },
        # LSE bridge nodes
        "British_American_Tobacco_LSE": {
            "type": "company",
            "sector": "consumer_goods",
            "ticker": "BATS.L",
            "description": "British American Tobacco plc (LSE), parent of BAT Kenya",
        },
        # Regulators
        "CBK": {
            "type": "regulator",
            "sector": "government",
            "ticker": None,
            "description": "Central Bank of Kenya — regulates all commercial banks",
        },
        "Energy_Regulatory_Commission": {
            "type": "regulator",
            "sector": "government",
            "ticker": None,
            "description": "Energy Regulatory Commission (EPRA) — regulates energy sector",
        },
        # LSE bridge: major UK investor
        "Standard_Chartered_UK": {
            "type": "company",
            "sector": "banking",
            "ticker": "STAN.L",
            "description": "Standard Chartered plc (LSE), major investor in Absa Kenya legacy",
        },
        # Additional LSE bridge nodes
        "Diageo_LSE": {
            "type": "company",
            "sector": "consumer_goods",
            "ticker": "DGE.L",
            "description": "Diageo plc (LSE), parent company of EABL via 50.03% stake",
        },
        "Vodafone_LSE": {
            "type": "company",
            "sector": "telecom",
            "ticker": "VOD.L",
            "description": "Vodafone Group (LSE), founding partner of Safaricom M-Pesa",
        },
    }

    # ── Define edges ─────────────────────────────────────────────────────
    # Each edge: (source, target, relationship_type, source_ref, date_confirmed)
    edges = [
        # Energy sector
        (
            "KenGen",
            "Kenya_Power",
            "supplier/customer",
            "KenGen annual report FY2024 — KenGen supplies ~60% of Kenya's electricity to KPLC",
            "2024-06-30",
        ),
        (
            "Kenya_Power",
            "Energy_Regulatory_Commission",
            "regulator/regulated",
            "Energy Act 2019 — EPRA regulates electricity tariffs and licensing",
            "2019-12-01",
        ),
        # Banking relationships
        (
            "KCB",
            "Safaricom",
            "partner",
            "KCB-M-Pesa strategic partnership press release, safaricom.co.ke (2014)",
            "2014-03-01",
        ),
        (
            "CBK",
            "KCB",
            "regulator/regulated",
            "Central Bank of Kenya Act — CBK regulates all commercial banks",
            "1966-01-01",
        ),
        (
            "CBK",
            "Equity_Bank",
            "regulator/regulated",
            "Central Bank of Kenya Act — CBK regulates all commercial banks",
            "1966-01-01",
        ),
        (
            "CBK",
            "Absa_Kenya",
            "regulator/regulated",
            "Central Bank of Kenya Act — CBK regulates all commercial banks",
            "1966-01-01",
        ),
        (
            "CBK",
            "Cooperative_Bank",
            "regulator/regulated",
            "Central Bank of Kenya Act — CBK regulates all commercial banks",
            "1966-01-01",
        ),
        (
            "CBK",
            "NCBA",
            "regulator/regulated",
            "Central Bank of Kenya Act — CBK regulates all commercial banks",
            "1966-01-01",
        ),
        # Telecom competition
        (
            "Safaricom",
            "Airtel_Kenya",
            "competitor",
            "Communications Authority of Kenya market share reports — telecom competition",
            "2015-01-01",
        ),
        (
            "Safaricom",
            "Telkom_Kenya",
            "competitor",
            "Communications Authority of Kenya market share reports — telecom competition",
            "2015-01-01",
        ),
        # Banking competition
        (
            "Equity_Bank",
            "Cooperative_Bank",
            "competitor",
            "NSE banking sector reports — commercial banking competition",
            "2010-01-01",
        ),
        (
            "KCB",
            "NCBA",
            "competitor",
            "NSE banking sector reports — commercial banking competition",
            "2019-01-01",
        ),
        (  # Absa vs KCB/Equity
            "Absa_Kenya",
            "KCB",
            "competitor",
            "NSE banking sector reports — commercial banking competition",
            "2010-01-01",
        ),
        # Parent/subsidiary
        (
            "British_American_Tobacco_LSE",
            "BAT_Kenya",
            "parent/subsidiary",
            "BAT plc annual report — BAT Kenya is a subsidiary of British American Tobacco plc",
            "2000-01-01",
        ),
        (
            "Safaricom",
            "M-Pesa",
            "parent/subsidiary",
            "Safaricom corporate structure — M-Pesa is Safaricom's mobile money product",
            "2007-03-01",
        ),
        # Agriculture
        (
            "EABL",
            "Farmers",
            "supplier/customer",
            "EABL sustainability report — sources barley from Kenyan farmers via KBL/EAML",
            "2020-01-01",
        ),
        (
            "NCPB",
            "Farmers",
            "distributor",
            "NCPB mandate — strategic grain reserve and fertilizer subsidy distribution",
            "1985-01-01",
        ),
        (
            "Yara_East_Africa",
            "Farmers",
            "supplier/customer",
            "Yara East Africa corporate website — fertilizer supply to Kenyan farmers",
            "2015-01-01",
        ),
        # LSE bridge: Standard Chartered and Absa legacy
        (
            "Standard_Chartered_UK",
            "Absa_Kenya",
            "investor/investee",
            "Standard Chartered legacy — Standard Chartered was a historical investor in Kenya's banking sector. Absa Kenya (formerly Barclays) has UK parent links.",
            "2000-01-01",
        ),
        # Cross-sector connections
        (
            "KenGen",
            "KCB",
            "partner",
            "KCB-KenGen financing agreement — KCB leads syndicated loans for KenGen projects",
            "2022-06-01",
        ),
        # Competition in consumer goods
        (
            "BAT_Kenya",
            "EABL",
            "competitor",
            "Consumer spending competition — both compete for discretionary consumer spend in Kenya",
            "2015-01-01",
        ),
        # Diageo → EABL parent/subsidiary
        (
            "Diageo_LSE",
            "EABL",
            "parent/subsidiary",
            "Diageo plc annual report — Diageo holds 50.03% stake in EABL",
            "2000-01-01",
        ),
        # Vodafone → Safaricom (historical founding partner)
        (
            "Vodafone_LSE",
            "Safaricom",
            "investor/investee",
            "Vodafone founding partner of Safaricom and M-Pesa technology — sold 35% stake to SA's Vodacom in 2017",
            "2000-01-01",
        ),
    ]

    # ── Add nodes with attributes ────────────────────────────────────────
    for node_name, attrs in entities.items():
        G.add_node(node_name, **attrs)

    # ── Add edges with attributes ────────────────────────────────────────
    for src, tgt, rel_type, source_ref, date_confirmed in edges:
        G.add_edge(
            src,
            tgt,
            relationship_type=rel_type,
            source_ref=source_ref,
            date_confirmed=date_confirmed,
        )

    return G


def convert_dates_to_str(obj):
    """Recursively convert date objects to strings for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_dates_to_str(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_dates_to_str(v) for v in obj]
    elif isinstance(obj, datetime):
        return obj.strftime("%Y-%m-%d")
    return obj


def graph_to_serializable(G: nx.DiGraph) -> dict:
    """Convert a NetworkX DiGraph to a JSON-serializable dictionary.

    Format matches node-link data format.
    """
    # Build node list
    nodes = []
    for n, attrs in G.nodes(data=True):
        node_data = {"id": n, **attrs}
        nodes.append(node_data)

    # Build edge list
    edges = []
    for u, v, attrs in G.edges(data=True):
        edge_data = {"source": u, "target": v, **attrs}
        edges.append(edge_data)

    return {"directed": True, "nodes": nodes, "edges": edges}


def main():
    """Build seed graph and save to disk."""
    print("Building seed graph...")
    G = build_seed_graph()

    print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    print(f"Nodes: {sorted(G.nodes())}")
    print(f"Edges:")
    for u, v, d in G.edges(data=True):
        print(f"  {u} --[{d['relationship_type']}]--> {v}")

    # Ensure data directory exists
    data_dir = os.path.join(PROJECT_ROOT, "data")
    os.makedirs(data_dir, exist_ok=True)

    # Save as JSON (node-link format)
    json_path = os.path.join(data_dir, "seed_graph.json")
    serializable = graph_to_serializable(G)
    serializable = convert_dates_to_str(serializable)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\nSaved seed graph JSON to {json_path}")

    # Save as GEXF (for Gephi/network visualization tools)
    # GEXF cannot serialize None values, so replace with empty strings
    gexf_path = os.path.join(data_dir, "seed_graph.gexf")
    G_gexf = G.copy()
    for node in G_gexf.nodes():
        for key in list(G_gexf.nodes[node].keys()):
            if G_gexf.nodes[node][key] is None:
                G_gexf.nodes[node][key] = ""
    nx.write_gexf(G_gexf, gexf_path, encoding="utf-8")
    print(f"Saved seed graph GEXF to {gexf_path}")

    # Summary stats
    rel_counts = {}
    for _, _, d in G.edges(data=True):
        rt = d["relationship_type"]
        rel_counts[rt] = rel_counts.get(rt, 0) + 1
    print(f"\nRelationship type distribution:")
    for rt, cnt in sorted(rel_counts.items()):
        print(f"  {rt}: {cnt}")

    return G


if __name__ == "__main__":
    main()