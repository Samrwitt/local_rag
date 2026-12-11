"""Ordered statistics and record disagreements are grounded in actual file rows."""
import unittest
from decimal import Decimal
from tests import test_collection_analysis as fixtures
from local_rag.collection_analysis import AnalysisPlan,analyze,try_question,number
from local_rag.ordered_analysis import position


class OrderedAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.files=fixtures.CollectionAnalysisTests();self.files.setUp()
    def tearDown(self):self.files.tearDown()

    def test_calendar_trend_has_exact_slope_and_contributing_records(self):
        path=self.files.table('sensors.csv',[['Date','Reading'],['2024-01-01','5'],['2024-01-03','9'],['2024-01-05','13']])
        result=analyze(AnalysisPlan(operation='trend',field='Reading',date_field='Date'),allowed_paths={path})
        self.assertEqual(Decimal(result['results'][0]['slope']),Decimal(2))
        self.assertEqual(result['results'][0]['axis_unit'],'day')
        self.assertEqual(len(result['claims'][0]['evidence_ids']),3)
        self.assertTrue(result['complete'])
        natural=try_question('trend in Reading by Date',allowed_paths={path})
        self.assertEqual(Decimal(natural['results'][0]['slope']),Decimal(2))
        ambiguous=try_question('trend of average Reading by Date',allowed_paths={path})
        self.assertTrue(ambiguous['needs_clarification'])

    def test_timeline_sorts_real_events_and_retains_cell_evidence(self):
        path=self.files.table('events.csv',[['Date','Event'],['2025-03-02','Second'],['2025-01-01','First'],['2025-04-03','Third']])
        result=try_question('timeline of Event by Date',allowed_paths={path})
        events=result['results'][0]['events']
        self.assertEqual([event['value'] for event in events],['First','Second','Third'])
        self.assertTrue(all(event['evidence_ids'] for event in events))
        self.assertTrue(result['complete'])

    def test_inconsistency_requires_entity_key_and_does_not_resolve_values(self):
        path=self.files.table('records.csv',[['ID','Value'],['A','1.0'],['A','1'],['B','2'],['B','4']])
        result=try_question('conflicts in Value by ID',allowed_paths={path})
        self.assertEqual(len(result['results']),1)
        self.assertEqual(result['results'][0]['group'],['B'])
        self.assertEqual([item['value'] for item in result['results'][0]['differing_values']],['2','4'])
        self.assertTrue(result['results'][0]['candidate_only'])
        self.assertEqual(len(result['results'][0]['evidence_ids']),2)
        unknown=try_question('conflicts in Value',allowed_paths={path})
        self.assertTrue(unknown['needs_clarification'])
        with self.assertRaises(ValueError):analyze(AnalysisPlan(operation='inconsistency',field='Value'),allowed_paths={path})

    def test_invalid_dates_and_insufficient_positions_prevent_complete_claim(self):
        path=self.files.table('bad.csv',[['Date','Value'],['2024-01-01','3'],['2024-02-30','7'],['','8']])
        result=analyze(AnalysisPlan(operation='trend',field='Value',date_field='Date'),allowed_paths={path})
        self.assertFalse(result['complete'])
        self.assertEqual(result['coverage']['invalid_dates'],1)
        self.assertEqual(result['coverage']['missing_values'],1)
        self.assertIsNone(result['results'][0]['slope'])
        self.assertEqual(len(result['evidence']),1)

    def test_filtered_trend_and_timezone_domains(self):
        path=self.files.table('years.csv',[['Year','Score'],['2022','3'],['2023','7'],['2024','11']])
        result=try_question('trend Score above 3 by Year',allowed_paths={path})
        self.assertEqual(Decimal(result['results'][0]['slope']),Decimal(4))
        self.assertEqual(result['coverage']['filtered_rows'],1)
        self.assertEqual(len(result['results'][0]['evidence_ids']),2)
        self.assertEqual(position('2024-01-01T03:00:00+03:00',number),position('2024-01-01T00:00:00Z',number))
        self.assertNotEqual(position('2024-01-01',number)[2],position('2024-01-01T00:00:00',number)[2])
