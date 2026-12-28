# Kenya Economic Knowledge Graph — Baseline Comparison

*Generated: 2026-12-28 13:03*

## Summary

Compares graph-propagation predictions against baselines across 5 historical events.

Entities with real price data: 4. Excluded synthetic-only entities: 18.

| Approach | Precision | Recall | F1-Score | TP | FP | FN |
|----------|-----------|--------|----------|----|----|----|
| Graph Propagation | n/a | 0.0% | n/a | 0 | 0 | 7 |
| Sector-Based | 35.7% | 71.4% | 47.6% | 5 | 9 | 2 |
| Random Baseline | 35.0% | 100.0% | 51.9% | 7 | 13 | 0 |

Random baseline F1 standard deviation over 1000 draws: 0.0%.

- Random baseline selects every candidate, so it is not random, for: EVT-HIST-001, EVT-HIST-002, EVT-HIST-003, EVT-HIST-004, EVT-HIST-005.
- Market-cap baseline not computed: no market cap value for Diageo_LSE, Vodafone_LSE.

## Per-Event Analysis

### EVT-HIST-001: CBK Rate Hike 2023

- **Date**: 2023-03-29
- **Source Entity**: CBK
- **Expected Direction**: negative

| Approach | Predicted | TP | FP | FN | Relevant |
|----------|-----------|----|----|----|----------|
| Graph Propagation | 0 | 0 | 0 | 1 | 1 |
| Random (mean) | 4 | 1.00 | 3.00 | 0.00 | 1 |
| Sector-Based | 1 | 0 | 1 | 1 | 1 |

### EVT-HIST-002: Kenya 2022 General Election

- **Date**: 2022-08-09
- **Source Entity**: CBK
- **Expected Direction**: negative

| Approach | Predicted | TP | FP | FN | Relevant |
|----------|-----------|----|----|----|----------|
| Graph Propagation | 0 | 0 | 0 | 1 | 1 |
| Random (mean) | 4 | 1.00 | 3.00 | 0.00 | 1 |
| Sector-Based | 4 | 1 | 3 | 0 | 1 |

### EVT-HIST-003: COVID-19 First Lockdown

- **Date**: 2020-03-15
- **Source Entity**: CBK
- **Expected Direction**: negative

| Approach | Predicted | TP | FP | FN | Relevant |
|----------|-----------|----|----|----|----------|
| Graph Propagation | 0 | 0 | 0 | 3 | 3 |
| Random (mean) | 4 | 3.00 | 1.00 | 0.00 | 3 |
| Sector-Based | 4 | 3 | 1 | 0 | 3 |

### EVT-HIST-004: Fuel Price Spike 2023

- **Date**: 2023-09-14
- **Source Entity**: Energy_Regulatory_Commission
- **Expected Direction**: negative

| Approach | Predicted | TP | FP | FN | Relevant |
|----------|-----------|----|----|----|----------|
| Graph Propagation | 0 | 0 | 0 | 1 | 1 |
| Random (mean) | 4 | 1.00 | 3.00 | 0.00 | 1 |
| Sector-Based | 3 | 1 | 2 | 0 | 1 |

### EVT-HIST-005: Safaricom M-Pesa Expansion 2024

- **Date**: 2024-07-01
- **Source Entity**: Safaricom
- **Expected Direction**: positive

| Approach | Predicted | TP | FP | FN | Relevant |
|----------|-----------|----|----|----|----------|
| Graph Propagation | 0 | 0 | 0 | 1 | 1 |
| Random (mean) | 4 | 1.00 | 3.00 | 0.00 | 1 |
| Sector-Based | 2 | 0 | 2 | 1 | 1 |

## Methodology

- Graph propagation uses the same function, depth and confidence threshold as the backtest.
- Random baseline averages 1000 seeded draws of the same size as the graph prediction (5 when the graph predicts nothing).
- Sector baseline selects all entities in the event's affected sectors.
- An entity is affected if its post-event return exceeds 0.5% in the expected direction.
- The event source, regulators, agencies, cooperatives and products are not scored.

## Limitations

- Synthetic prices are excluded, so entities without real price history are not scored.
- The graph has 22 nodes and 22 edges.
- Market cap values are undated approximations.
