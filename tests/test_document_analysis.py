"""Generic source-owned document analysis; no domain schemas or model answers."""
import unittest
from unittest.mock import patch
from local_rag.document_analysis import compare_labeled_evidence,summarize_evidence


class DocumentAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.hits=[{'path':'/public/optics-a.txt','name':'optics-a.txt','text':'Probe material: Quartz\nIntegration width: 19 ns'},
                   {'path':'/public/optics-b.txt','name':'optics-b.txt','text':'PROBE MATERIAL: Germanium\nIntegration width: 23 ns'}]

    def test_requested_actual_labels_compare_with_source_owned_claims(self):
        with patch('local_rag.local_ai._post_json',side_effect=AssertionError('deterministic fields need no model')):
            result=compare_labeled_evidence('Compare probe material and integration width.',self.hits)
        self.assertEqual(len(result['claims']),4)
        self.assertEqual(len(result['sources']),2)
        self.assertFalse(result.get('answer_incomplete',False))
        self.assertIn('19 ns',result['answer']);self.assertIn('23 ns',result['answer'])
        self.assertEqual(len(result['comparison_fields']),2)
        ids={item['evidence_id'] for item in result['evidence']}
        self.assertTrue(all(set(claim['evidence_ids'])<=ids for claim in result['claims']))

    def test_missing_or_conflicting_attributes_are_not_filled_from_other_files(self):
        hits=[*self.hits,{'path':'/public/unknown.txt','name':'unknown.txt','text':'Probe material: Glass\nProbe material: Polymer'}]
        result=compare_labeled_evidence('Compare probe material and integration width.',hits)
        self.assertTrue(result['answer_incomplete'])
        self.assertEqual(len(result['missing_attributes']),2)
        unknown=next(source for source in result['sources'] if source['name']=='unknown.txt')
        evidence={item['evidence_id']:item for item in result['evidence']}
        self.assertFalse(any('ns' in evidence[ref]['quote'] for ref in unknown['evidence_ids']))
        self.assertIsNone(compare_labeled_evidence('Compare the certification grade.',self.hits))

    def test_short_summary_keeps_all_stated_facts_and_uncertainty_without_rewriting(self):
        text='The trace contains four peaks. The amplitude rose overnight. The cause is not known.'
        result=summarize_evidence('Summarize the trace and its uncertainty.',[{'path':'/public/trace.txt','name':'trace.txt','text':text}])
        self.assertEqual(len(result['claims']),3)
        self.assertIn('cause is not known',result['answer'])
        self.assertFalse(result['grounding']['semantic_completeness_verified'])
        self.assertEqual(result['evidence_coverage']['scored_passages'],3)

    def test_summary_budget_discloses_unrepresented_documents(self):
        hits=[{'path':f'/public/{i}.txt','name':f'{i}.txt','text':'This long observation requires several words to preserve its meaning.'} for i in range(8)]
        result=summarize_evidence('Summarize these notes.',hits,word_budget=5)
        self.assertTrue(result['answer_incomplete'])
        self.assertEqual(result['evidence_coverage']['scored_passages'],8)
        self.assertEqual(result['evidence_coverage']['represented_files'],0)
