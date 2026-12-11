"""The renderer accepts source identities, never arbitrary generated factual prose."""
import json
import unittest
from unittest.mock import patch
from local_rag.grounding import passages, render_selection, answer_with_evidence
from local_rag.content_inspect import extraction_grounded_answer


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.hits=[{'path':'/allowed/alpha.txt','name':'alpha.txt','ordinal':2,
                    'text':'Renewal requires 17 days of notice. Storage lasts 3 years.'},
                   {'path':'/allowed/beta.txt','name':'beta.txt','ordinal':7,
                    'text':'Renewal requires 42 days of notice. Storage lasts 9 years.'}]

    def test_stable_content_aware_id_and_offsets(self):
        evidence=passages(self.hits)
        self.assertEqual(evidence,passages(self.hits))
        for item in evidence:
            hit=next(h for h in self.hits if h['path']==item['path'])
            loc=item['locator'];self.assertEqual(hit['text'][loc['start']:loc['end']],item['quote'])
        changed=passages([{**self.hits[0],'text':'Renewal requires 18 days of notice.'}])
        self.assertEqual(changed[0]['source_id'],evidence[0]['source_id'])
        self.assertNotEqual(changed[0]['evidence_id'],evidence[0]['evidence_id'])

    def test_every_claim_has_exact_support_and_only_used_source_cards(self):
        evidence=passages(self.hits)
        result=render_selection({'answerable':True,'evidence_ids':[evidence[0]['evidence_id']]},evidence)
        self.assertEqual(result['claims'][0]['text'],evidence[0]['quote'])
        self.assertEqual(result['claims'][0]['evidence_ids'],[evidence[0]['evidence_id']])
        self.assertEqual([s['path'] for s in result['sources']],['/allowed/alpha.txt'])
        self.assertNotIn('beta.txt',result['answer'])
        self.assertEqual(result['sources'][0]['anchors'],['Part 3'])

    def test_unknown_stale_extra_prose_and_inconsistent_references_rejected(self):
        evidence=passages(self.hits);ref=evidence[0]['evidence_id']
        for selection in [{'answerable':True,'evidence_ids':['invented']},
                          {'answerable':True,'evidence_ids':[ref,ref]},
                          {'answerable':False,'evidence_ids':[ref]},
                          {'answerable':True,'evidence_ids':[ref],'claim':'Storage means a right to terminate.'}]:
            with self.subTest(selection=selection),self.assertRaises(ValueError):
                render_selection(selection,evidence)
        with self.assertRaises(ValueError):
            render_selection({'answerable':True,'evidence_ids':[ref]},evidence,required_sources={e['source_id'] for e in evidence})
        result=render_selection({'answerable':False,'evidence_ids':[]},evidence)
        self.assertTrue(result['abstained']);self.assertEqual(result['sources'],[])

    def test_model_selects_all_compared_passages_without_rewriting_relationships(self):
        response={'message':{'content':json.dumps({'answerable':True,'evidence_ids':['E1','E2','E3','E4']})}}
        with patch('local_rag.local_ai._post_json',return_value=response) as post:
            result=answer_with_evidence('Compare notice and storage.',self.hits,base_url='http://localhost:11435',model='qwen3.5:0.8b',comparison=True)
        self.assertTrue(result['llm_used']);self.assertEqual(len(result['claims']),4)
        self.assertEqual(len(result['sources']),2)
        self.assertIn('Storage lasts 9 years.',result['answer'])
        self.assertNotIn('terminate',result['answer'])
        self.assertNotIn('tools',post.call_args.args[1])

    def test_invalid_selection_declines_without_dumping_sources(self):
        for refs in [['E1'],['outside']]:
            with patch('local_rag.local_ai._post_json',return_value={'message':{'content':json.dumps({'answerable':True,'evidence_ids':refs})}}):
                result=answer_with_evidence('Compare these files.',self.hits,base_url='http://localhost:11435',model='local',comparison=True)
            self.assertFalse(result['llm_used']);self.assertTrue(result['answer_incomplete'])
            self.assertIn('grounding_error',result)
            self.assertEqual(result['sources'],[])
            self.assertEqual(result['claims'],[])
            self.assertNotIn('Stated in',result['answer'])

    def test_label_extraction_points_to_actual_supporting_file(self):
        hits=[{'path':'/allowed/wrong.txt','name':'wrong.txt','text':'Unrelated file: salary 44.'},
              {'path':'/allowed/right.txt','name':'right.txt','ordinal':8,'text':'Project notes\nReference code: ZX829\nResponsible team: Product research'}]
        result=extraction_grounded_answer('What is the reference code?',hits)
        self.assertEqual(result['claims'][0]['value'],'ZX829')
        self.assertEqual(result['sources'][0]['path'],'/allowed/right.txt')
        self.assertIn('Reference code: ZX829',result['evidence'][0]['quote'])
        self.assertEqual(result['sources'][0]['anchors'],['Part 9'])

    def test_late_extraction_uses_actual_chunk_not_retrieved_first_chunk(self):
        text='Introduction without the answer.\nReference code: LATE791'
        hit={'path':'/allowed/late.txt','name':'late.txt','ordinal':None,'text':text,
             'text_segments':[{'ordinal':0,'start':0,'end':31},{'ordinal':12,'start':32,'end':len(text)}]}
        result=extraction_grounded_answer('What is the reference code?',[hit])
        self.assertEqual(result['evidence'][0]['locator']['ordinal_end'],12)
        self.assertIn('13',result['sources'][0]['anchors'][0])

    def test_language_inference_is_labeled_and_has_input_provenance(self):
        from local_rag.content_inspect import language_grounded_answer
        result=language_grounded_answer([{'path':'/allowed/letter.txt','name':'letter.txt',
                'text':'This is an English letter. The project team will review the document and send the results next week. We have collected all the required information.'}])
        self.assertTrue(result['grounding']['inferred'])
        self.assertEqual(result['claims'][0]['kind'],'inferred')
        self.assertIn('inferred',result['answer'])

    def test_grouped_calculations_reference_only_their_own_records(self):
        from tests.test_collection_analysis import CollectionAnalysisTests
        from local_rag.collection_analysis import AnalysisPlan,analyze
        fixture=CollectionAnalysisTests();fixture.setUp()
        try:
            path=fixture.table('measurements.csv',[['Team','Value'],['A','3'],['B','11'],['A','7']])
            result=analyze(AnalysisPlan(operation='sum',field='Value',group_by=['Team']),allowed_paths={path})
            by_id={item['evidence_id']:item for item in result['evidence']}
            self.assertEqual(len(result['claims']),2)
            for row in result['results']:
                refs=[by_id[ref] for ref in row['evidence_ids']]
                self.assertEqual({item['record_values']['Team'] for item in refs},set(row['group']))
                self.assertEqual(sum(int(item['value']) for item in refs),int(row['sum']))
        finally:fixture.tearDown()

    def test_collection_batches_examine_every_passage_and_disclose_work_limits(self):
        from local_rag.grounding import answer_collection
        hits=[{'path':f'/allowed/{i}.txt','name':f'{i}.txt','text':f'Sensor {i} recorded '+('measurement '*25)+'.'} for i in range(14)]
        visited=[]
        def select(question,evidence,**kwargs):
            visited.extend(item['evidence_id'] for item in evidence)
            return {**render_selection({'answerable':True,'evidence_ids':[item['evidence_id'] for item in evidence]},evidence),'llm_latency_ms':1}
        with patch('local_rag.grounding._select_evidence',side_effect=select):
            result=answer_collection('Summarize every sensor record.',hits,base_url='http://localhost:11435',model='local')
        self.assertEqual(len(visited),len(passages(hits)))
        self.assertEqual(set(visited),{item['evidence_id'] for item in passages(hits)})
        self.assertGreater(result['evidence_coverage']['batches'],1)
        self.assertTrue(result['grounding']['all_supplied_passages_examined'])
        with patch('local_rag.grounding._select_evidence',side_effect=select):
            partial=answer_collection('Summarize every sensor record.',hits,base_url='http://localhost:11435',model='local',max_batches=1)
        self.assertTrue(partial['answer_incomplete'])
        self.assertFalse(partial['grounding']['all_supplied_passages_examined'])
        self.assertLess(partial['evidence_coverage']['examined_passages'],len(passages(hits)))

    def test_native_stream_measures_model_ttft_without_exposing_unverified_tokens(self):
        import io
        from local_rag.local_ai import _post_json
        stream=io.BytesIO(b'{"message":{"content":"{\\"answerable\\":false,"},"done":false}\n'+
                          b'{"message":{"content":"\\"evidence_ids\\":[]}"},"done":true,"eval_count":9,"eval_duration":1000000000}\n')
        with patch('local_rag.local_ai.request.urlopen',return_value=stream):
            result=_post_json('http://localhost/api/chat',{'stream':True})
        self.assertEqual(json.loads(result['message']['content']),{'answerable':False,'evidence_ids':[]})
        self.assertGreaterEqual(result['time_to_first_token_ms'],0)
        self.assertEqual(result['eval_count'],9)
        with patch('local_rag.local_ai.request.urlopen',return_value=io.BytesIO(b'{"message":{"content":"partial"},"done":false}\n')):
            with self.assertRaises(ValueError):_post_json('http://localhost/api/chat',{'stream':True})

    def test_factual_filename_constraints_are_not_replaced_by_other_sources(self):
        hits=[{'path':'/allowed/other.txt','name':'other.txt','text':'Calibration profile: STANDARD-A'},
              {'path':'/allowed/chosen.txt','name':'chosen.txt','text':'Calibration profile: LOW-NOISE'}]
        result=extraction_grounded_answer('What is the calibration profile in chosen.txt?',hits)
        self.assertEqual(result['claims'][0]['value'],'LOW-NOISE')
        self.assertEqual(result['sources'][0]['name'],'chosen.txt')
        self.assertIsNone(extraction_grounded_answer('What is the calibration profile in absent.txt?',hits))
