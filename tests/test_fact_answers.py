"""Readable factual answers across domains; no private documents or names."""
import unittest
from unittest.mock import patch
from local_rag.fact_answers import numeric_fact_answer
from local_rag.grounding import evidence_overview,answer_with_evidence,render_selection,passages
from local_rag.content_inspect import extraction_grounded_answer


class FactAnswerTests(unittest.TestCase):
    def setUp(self):
        self.hit={'path':'/public/vega.txt','name':'vega.txt','source_uid':'vega-source','ordinal':3,
                  'text':'Vega calibration results\nChecks Observed Normalized Percentile\nOverall Vega Result 42.00 61.25 88%'}

    def test_row_request_labels_every_measure_and_attaches_only_support(self):
        unrelated={'path':'/public/other.txt','name':'other.txt','text':'Another report\nGrade Report'}
        result=numeric_fact_answer('What is my Vega result?',[unrelated,self.hit])
        self.assertEqual(result['answer'],'Your observed value is **42.00**, your normalized value is **61.25**, and your percentile is **88%**.')
        self.assertEqual([s['path'] for s in result['sources']],[self.hit['path']])
        self.assertEqual(result['claims'][0]['values'][1],{'label':'Normalized','value':'61.25'})
        self.assertIn('Checks Observed Normalized Percentile',result['evidence'][0]['quote'])
        self.assertEqual(result['sources'][0]['anchors'],['Part 4'])

    def test_requested_column_and_document_context_do_not_borrow_values(self):
        correct={'path':'/public/level4.txt','name':'level4.txt','text':'Level 4 report\nMeasure: 72\nPercentile: 91%'}
        result=numeric_fact_answer('What is the percentile I got in level 4?',[self.hit,correct])
        self.assertEqual(result['answer'],'Your percentile is **91%**.')
        self.assertEqual(result['sources'][0]['path'],correct['path'])
        self.assertIsNone(numeric_fact_answer('What is the percentile I got in level 4?',[self.hit]))

    def test_numbered_subject_and_split_scan_fields_return_supported_parts(self):
        scan={'path':'/public/scan.jpg','name':'scan.jpg',
              'text':'Calibration certificate for Level 4\nAverage mark\n82%\nPercentile\n91.4'}
        result=extraction_grounded_answer('What is my level 4 percentile and raw score?',[self.hit,scan])
        self.assertEqual(result['answer'],'Your percentile is **91.4**. I couldn’t verify the raw score.')
        self.assertTrue(result['answer_incomplete'])
        self.assertEqual(result['evidence'][0]['quote'],'Percentile\n91.4')
        self.assertEqual([source['path'] for source in result['sources']],[scan['path']])
        self.assertIsNone(extraction_grounded_answer('What is my level 5 percentile and raw score?',[scan]))
        scan['text']+='\nRaw score\n76'
        result=extraction_grounded_answer('What is my raw score and percentile in level 4?',[scan])
        self.assertEqual(result['answer'],'Your raw score is **76** and your percentile is **91.4**.')
        self.assertFalse(result['answer_incomplete'])

    def test_passport_zone_requires_valid_checks_and_cites_only_number(self):
        # Synthetic document with fictitious details and internally consistent check digits.
        top='P<UTOSAMPLE<<TEST'.ljust(44,'<')
        bottom='L898902C36UTO7408122F1204159ZE184226B<<<<<10'
        hit={'path':'/public/synthetic.jpg','name':'synthetic.jpg','text':f'PASSPORT\n{top}\n{bottom}'}
        result=extraction_grounded_answer('What is my passport number?',[hit])
        self.assertEqual(result['answer'],'Your passport number is **L898902C3**.')
        self.assertEqual(result['evidence'][0]['quote'],'L898902C3')
        corrupt={**hit,'text':hit['text'].replace('L898902C3','L898902C4')}
        self.assertIsNone(extraction_grounded_answer('What is my passport number?',[corrupt]))
        conflict={**hit,'path':'/public/other.jpg','text':'Passport Number: XX0001234'}
        self.assertIsNone(extraction_grounded_answer('What is my passport number?',[hit,conflict]))

    def test_other_domain_pipe_headers_and_numeric_row_labels(self):
        hit={'path':'/public/pump.txt','name':'pump.txt','text':'| Unit | Raw value | Adjusted value |\n| Pump 8 | 13.2 | 12.7 |'}
        result=numeric_fact_answer('What is the adjusted value for Pump 8?',[hit])
        self.assertEqual(result['answer'],'The adjusted value is **12.7**.')
        self.assertNotIn('13.2',result['answer'])

    def test_sentence_preserves_acronyms_units_and_numeric_strings(self):
        hit={'path':'/public/sensor.txt','name':'sensor.txt','text':'| Test | Raw-Score | T-Score | Speed |\n| Sensor check | 17.00 | 25.40 | 82 |'}
        result=numeric_fact_answer('What is my sensor check?',[hit])
        self.assertEqual(result['answer'],'Your raw score is **17.00**, your T-score is **25.40**, and your speed is **82**.')
        self.assertEqual(result['claims'][0]['values'][1],{'label':'T-Score','value':'25.40'})

    def test_conflicting_values_and_ambiguous_headers_are_not_guessed(self):
        other={**self.hit,'path':'/public/new.txt','text':self.hit['text'].replace('88%','81%')}
        self.assertIsNone(numeric_fact_answer('What is my Vega result?',[self.hit,other]))
        ambiguous={**self.hit,'text':'Checks Raw Value Adjusted Value Percentile\nOverall Vega Result 42.00 61.25 88%'}
        self.assertIsNone(numeric_fact_answer('What is my Vega result?',[ambiguous]))

    def test_repeated_chunks_do_not_duplicate_answer(self):
        hit={**self.hit,'text':self.hit['text']+'\n'+self.hit['text']}
        result=numeric_fact_answer('What is my Vega result?',[hit])
        self.assertEqual(result['answer'].count('42.00'),1)

    def test_supported_numeric_fact_works_without_model_and_legacy_path(self):
        with patch('local_rag.local_ai._post_json',side_effect=AssertionError('No model needed')):
            result=answer_with_evidence('What is my Vega result?',[self.hit],base_url='http://localhost:11435',model='local')
        self.assertIn('61.25',result['answer'])
        self.assertEqual(extraction_grounded_answer('What is my Vega result?',[self.hit])['answer'],result['answer'])

    def test_failure_has_no_raw_excerpts_or_unrelated_source_chips(self):
        result=evidence_overview('What is my percentile in level 9?',[self.hit])
        self.assertTrue(result['abstained']);self.assertTrue(result['answer_incomplete'])
        self.assertEqual(result['sources'],[]);self.assertEqual(result['claims'],[])
        self.assertNotIn('42.00',result['answer']);self.assertNotIn('Stated',result['answer'])
        self.assertLess(len(result['answer']),100)

    def test_selected_facts_are_deduplicated_without_debug_headings(self):
        hits=[{'path':'/public/notes.txt','name':'notes.txt','ordinal':1,'text':'The device needs two approvals.'},
              {'path':'/public/notes.txt','name':'notes.txt','ordinal':2,'text':'The device needs two approvals.'}]
        evidence=passages(hits)
        result=render_selection({'answerable':True,'evidence_ids':[e['evidence_id'] for e in evidence]},evidence)
        self.assertEqual(result['answer'],'The device needs two approvals.')
        self.assertEqual(len(result['sources']),1)

class FactAnswerApiTests(unittest.TestCase):
    def test_api_answers_labelled_result_without_model_or_irrelevant_sources(self):
        import asyncio,tempfile
        from pathlib import Path
        import httpx
        from local_rag import server,store,vector_index
        with tempfile.TemporaryDirectory() as folder,patch('local_rag.store.sqlite_store.INDEX_PATH',Path(folder)/'index.sqlite'):
            vector_index.invalidate();paths=[]
            docs={'vega.txt':'Vega results\nChecks Observed Normalized Percentile\nOverall Vega Result 42.00 61.25 88%',
                  'level4.txt':'Level 4 report\nPercentile: 91%',
                  'noise.txt':'A table of contents\nGrade Report'}
            for name,text in docs.items():
                path=Path(folder)/name;path.write_text(text);paths.append(str(path))
                store.register_stub({'path':str(path),'name':name,'kind':'text','status':'active'})
                with store.connect() as conn:
                    conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(path),text,'text'));conn.commit()
            chat=store.create_chat(title='Public fact presentation');store.attach_paths(chat['id'],paths)
            async def send():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                    first=await client.post('/api/query',json={'question':'What is the percentile I got in level 4?','chat_id':chat['id'],'mode':'local'})
                    second=await client.post('/api/query',json={'question':'What is my Vega result?','chat_id':chat['id'],'mode':'ollama'})
                    return first,second
            with patch('local_rag.server.get_ai_status',return_value={'reachable':False}),patch('local_rag.local_ai._post_json',side_effect=AssertionError('No model needed')):
                first,second=asyncio.run(send())
            self.assertEqual(first.status_code,200);self.assertEqual(second.status_code,200)
            self.assertIn('91%',first.json()['answer']);self.assertNotIn('88%',first.json()['answer'])
            response=second.json()
            self.assertIn('61.25',response['answer']);self.assertIn('normalized',response['answer'])
            self.assertEqual([s['name'] for s in response['sources']],['vega.txt'])
            self.assertFalse(response['llm_used']);self.assertNotIn('Stated in',response['answer'])
            vector_index.invalidate()

    def test_native_read_can_answer_numeric_row_before_model_selection(self):
        import tempfile
        from pathlib import Path
        from local_rag import store
        from local_rag.question_execution import execute_question
        with tempfile.TemporaryDirectory() as folder,patch('local_rag.store.sqlite_store.INDEX_PATH',Path(folder)/'index.sqlite'):
            path=Path(folder)/'vega.txt'
            path.write_text('Vega results\nChecks Observed Normalized Percentile\nOverall Vega Result 42.00 61.25 88%')
            store.register_stub({'path':str(path),'name':path.name,'kind':'text','status':'active'})
            with patch('local_rag.local_ai._post_json',side_effect=AssertionError('Native inspection suffices')):
                result=execute_question('What is my Vega result?',[],allowed_paths={str(path)},base_url='http://localhost:11435',model='local')
            self.assertIn('61.25',result['answer']);self.assertFalse(result['llm_used'])
            self.assertEqual(result['sources'][0]['path'],str(path))
            self.assertEqual(result['evidence'][0]['locator']['offset_scope'],'on_demand_native')


if __name__=='__main__':unittest.main()
