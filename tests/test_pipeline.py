import os
import sys
import unittest
from unittest import mock

import networkx as nx
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import baselines
import data_fetcher
import expansion_agent
import graph_builder
import propagation


class PropagationTests(unittest.TestCase):
    def test_edges_dated_on_or_after_event_are_skipped(self):
        graph = nx.DiGraph()
        graph.add_edge('a', 'old', relationship_type='partner', date_confirmed='2019-01-01')
        graph.add_edge('a', 'same_day', relationship_type='partner', date_confirmed='2020-01-01')
        graph.add_edge('a', 'late', relationship_type='partner', date_confirmed='2024-06-30')
        reached = propagation.bfs_propagate(graph, 'a', '2020-01-01')
        self.assertEqual([r['entity'] for r in reached], ['old'])

    def test_fuel_price_event_reaches_kenya_power(self):
        graph = graph_builder.build_seed_graph()
        reached = propagation.bfs_propagate(graph, 'Energy_Regulatory_Commission', '2023-09-14')
        self.assertIn('Kenya_Power', [r['entity'] for r in reached])

    def test_unsupported_investor_edge_is_absent(self):
        graph = graph_builder.build_seed_graph()
        self.assertFalse(graph.has_edge('Standard_Chartered_UK', 'Absa_Kenya'))

    def test_synthetic_rows_are_excluded(self):
        frame = pd.DataFrame({'entity_name': ['a', 'b'], 'data_source': ['yfinance', 'synthetic']})
        real, synthetic_only = propagation.split_synthetic(frame)
        self.assertEqual(list(real['entity_name']), ['a'])
        self.assertEqual(synthetic_only, {'b'})


class BaselineTests(unittest.TestCase):
    def test_event_source_is_not_counted_as_affected(self):
        index = pd.bdate_range('2023-03-01', periods=60)
        frame = pd.concat([
            pd.DataFrame({'entity_name': name, 'close': range(100, 40, -1)}, index=index)
            for name in ('source', 'other')
        ])
        event = {'source_entity': 'source', 'expected_direction': 'negative',
                 'window_days': 5, 'date': '2023-03-29'}
        self.assertEqual(
            baselines.evaluate_predictions({}, frame, event, {'source', 'other'}), (0, 0, 1, 1))


class ExpansionTests(unittest.TestCase):
    def test_keywords_match_whole_words(self):
        self.assertEqual(expansion_agent.extract_entities_from_text('tripod scombroid'), [])
        self.assertEqual(expansion_agent.classify_event_type('a defined tripod at the refinery'), 'general')

    def test_subsidiary_name_does_not_match_parent(self):
        found = [e for e, _ in expansion_agent.extract_entities_from_text(
            'British American Tobacco Kenya results')]
        self.assertEqual(found, ['BAT_Kenya'])

    def test_augmentation_keeps_curated_edges_and_adds_no_self_loops(self):
        graph = graph_builder.build_seed_graph()
        augmented, _ = expansion_agent.augment_graph(graph, expansion_agent.define_simulated_events())
        self.assertEqual(list(nx.selfloop_edges(augmented)), [])
        for source, target, attrs in graph.edges(data=True):
            self.assertIn(attrs, list(augmented.get_edge_data(source, target).values()))


class FetcherTests(unittest.TestCase):
    info = {'ticker_yf': None, 'ticker_nse': None, 'ticker_stooq': None,
            'sector': 'banking', 'base_price': 10.0}

    def test_synthetic_series_is_reproducible(self):
        first = data_fetcher.generate_synthetic_data('x', self.info)
        second = data_fetcher.generate_synthetic_data('x', self.info)
        pd.testing.assert_frame_equal(first, second)

    def test_synthetic_fallback_is_recorded_as_sparse(self):
        _, record = data_fetcher.fetch_entity_data('x', self.info)
        self.assertEqual(record['entity'], 'x')

    def test_world_bank_outage_reports_every_indicator_failed(self):
        with mock.patch.object(data_fetcher.requests, 'get',
                               side_effect=data_fetcher.requests.ConnectionError('offline')):
            results, failed = data_fetcher.fetch_worldbank_kenya_data()
        self.assertEqual(results, {})
        self.assertEqual(len(failed), 5)


if __name__ == '__main__':
    unittest.main()
