"""General evidence investigation contracts; public prose, isolated real files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from local_rag import store
from local_rag.grounding import evidence_item
from local_rag.investigation_tools import InvestigationTools,ReadRequest,SearchRequest
from local_rag.question_execution import AnswerDraft,bind_claims,execute_question,Budget,VERSION


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.db=patch('local_rag.store.sqlite_store.INDEX_PATH',self.root/'index.sqlite');self.db.start()
        self.path=self.file('procedure.txt','Access is paused until the identity check is complete. The check prevents an impersonator from receiving a badge.')

    def tearDown(self):self.db.stop();self.tmp.cleanup()

    def file(self,name,text,*,indexed=True):
        path=self.root/name;path.write_text(text)
        store.register_stub({'path':str(path),'name':name,'kind':'text','status':'active'})
        if indexed:
            with store.connect() as conn:
                conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)',(str(path),text,'text'));conn.commit()
        return str(path)

    def model(self,replies):
        plan=replies[0];responses=iter(replies[1:])
        def answer(budget,system,*args,**kwargs):
            budget.calls+=1
            if system.startswith('Plan how'):return plan
            result=next(responses)
            return result
        return patch.object(Budget,'json',answer)

    def test_reader_keeps_related_sentences_and_late_indexed_sections(self):
        with store.connect() as conn:
            conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,27,?,?)',(self.path,'The exception requires two independent approvals.','text'));conn.commit()
        tools=InvestigationTools({self.path});out=tools.read({'source':'S1'})
        self.assertTrue(out.complete);self.assertIn('impersonator',out.evidence[0]['quote'])
        self.assertEqual(out.evidence[-1]['locator']['ordinal'],27)
        with patch('local_rag.investigation_tools.authorized_local_path',side_effect=AssertionError('cache must suffice')):
            self.assertEqual(tools.read({'source':'S1'}),out)

    def test_refresh_replaces_stale_content_and_requires_authorization(self):
        tools=InvestigationTools({self.path});tools.read({'source':'S1'})
        Path(self.path).write_text('Access now requires a signed approval from the supervisor.')
        refreshed=tools.read({'source':'S1','refresh':True})
        self.assertIn('signed approval',refreshed.evidence[0]['quote'])
        self.assertEqual(refreshed.evidence[0]['locator']['offset_scope'],'on_demand_native')
        self.assertEqual(tools.read({'source':'/etc/passwd'}).status,'denied')

    def test_search_scope_applied_before_limit_and_parameters_strict(self):
        for n in range(15):self.file(f'outside{n}.txt','identity identity check check check')
        tools=InvestigationTools({self.path})
        aliases=tools.search({'query':'identity','limit':1})
        self.assertEqual([tools.sources[a]['path'] for a in aliases],[self.path])
        for request in [{'source':'S1','refresh':'false'},{'source':'S1','shell':'cat /etc/passwd'}]:
            with self.assertRaises(ValueError):ReadRequest.model_validate(request)
        with self.assertRaises(ValueError):SearchRequest.model_validate({'query':'identity','limit':100})

    def test_empty_scope_and_av_never_read_originals(self):
        tools=InvestigationTools(set(),[{'path':self.path}]);self.assertEqual(tools.sources,{})
        path=self.file('recording.txt','metadata');
        with store.connect() as conn:conn.execute("UPDATE files SET kind='video' WHERE path=?",(path,));conn.commit()
        tools=InvestigationTools({path});self.assertEqual(tools.read({'source':'S1','refresh':True}).status,'unsupported')

    def test_context_expansion_budget_and_no_unrelated_fallback(self):
        tools=InvestigationTools({self.path},max_chars=30)
        self.assertFalse(tools.read({'source':'S1'}).complete)
        replies=[{'objective':'Explain access delay','aspects':['cause'],'queries':[],'scope':'relevant','presentation':'explanation'},
                 {'evidence_ids':[]},{'evidence_ids':[]}]
        with self.model(replies):
            answer=execute_question('Why is access delayed?',[{'path':self.path}],allowed_paths={self.path},base_url='http://localhost:11435',model='local')
        self.assertTrue(answer['abstained']);self.assertEqual(answer['sources'],[])
        self.assertNotIn('impersonator',answer['answer']);self.assertEqual(answer['failure']['reason'],'missing_information')
        self.assertTrue(any(step.get('refresh') for step in answer['execution']['tools']))

    def test_exact_source_explanation_keeps_own_source_and_statement_label(self):
        replies=[{'objective':'Explain access delay','aspects':['cause'],'queries':[],'scope':'relevant','presentation':'explanation'},
                 {'evidence_ids':['E1','E1']},
                 {'supported':[0,0],'answers_question':True,'missing':[]}]
        with self.model(replies):
            result=execute_question('Why is access delayed?',[{'path':self.path}],allowed_paths={self.path},base_url='http://localhost:11435',model='local')
        self.assertFalse(result['abstained']);self.assertEqual(result['claims'][0]['kind'],'directly_stated')
        self.assertEqual(result['sources'][0]['path'],self.path)
        self.assertEqual(len(result['claims']),1)
        self.assertFalse(result['grounding']['semantic_completeness_verified'])

    def test_review_rejects_negation_reversal_and_irrelevant_claims(self):
        replies=[{'objective':'Explain access','aspects':['cause'],'queries':[],'scope':'relevant','presentation':'answer'},
                 {'evidence_ids':['E1']},
                 {'supported':[],'answers_question':False,'missing':['cause']},
                 {'evidence_ids':[]}]
        with self.model(replies):
            result=execute_question('Why is access delayed?',[{'path':self.path}],allowed_paths={self.path},base_url='http://localhost:11435',model='local')
        self.assertTrue(result['abstained']);self.assertNotIn('already been approved',result['answer']);self.assertEqual(result['claims'],[])

    def test_unknown_reference_or_new_arithmetic_is_rejected(self):
        item=evidence_item({'path':self.path},'A period lasts 12 days.')
        for refs,text in [(['invented'],'A period lasts 12 days.'),([item['evidence_id']],'Two periods last 24 days.')]:
            with self.assertRaises(ValueError):bind_claims(AnswerDraft(claims=[{'text':text,'evidence_ids':refs}]),[item])

    def test_cancelled_before_model_and_missing_original_reason(self):
        with patch.object(Budget,'json',side_effect=TimeoutError):
            result=execute_question('Explain access',[{'path':self.path}],allowed_paths={self.path},base_url='http://localhost:11435',model='local')
        self.assertEqual(result['failure']['reason'],'resource_limit')
        missing=self.file('missing.txt','',indexed=False);Path(missing).unlink()
        self.assertEqual(InvestigationTools({missing}).read({'source':'S1'}).status,'missing')

    def test_unfamiliar_table_question_uses_validated_filters_and_decimal_backend(self):
        from local_rag.table_planning import plan_table_question
        path=self.file('measurements.csv','Dept,Wait\nNorth,4\nNorth,8\nSouth,22\n')
        tools=InvestigationTools({path});choice={'operation':'mean','field':'Wait','groups':[],
            'conditions':[{'field':'Dept','op':'eq','value':'North'}],'mode':'all','date_field':None}
        with patch.object(Budget,'json',side_effect=[choice,{'faithful':True,'reason':'method and condition retained'}]):
            result=plan_table_question('Typical waiting time for the North unit?',tools,Budget(),base_url='http://localhost:11436',model='local')
        self.assertEqual(result['results'][0]['mean'],'6')
        self.assertEqual(result['plan']['filters'][0]['value'],'North')
        self.assertEqual(result['grounding']['mode'],'deterministic_record_calculation')
        self.assertTrue(result['claims'][0]['evidence_ids'])

    def test_model_table_plan_cannot_omit_conditions_or_invent_columns(self):
        from local_rag.table_planning import plan_table_question
        path=self.file('measurements.csv','Dept,Wait\nNorth,4\nSouth,22\n')
        choice={'operation':'mean','field':'Wait','groups':[],'conditions':[],'mode':'all','date_field':None}
        with patch.object(Budget,'json',side_effect=[choice,{'faithful':False,'reason':'condition omitted'}]):
            result=plan_table_question('Typical waiting time for the North unit?',InvestigationTools({path}),Budget(),base_url='http://localhost:11436',model='local')
        self.assertTrue(result['needs_clarification']);self.assertEqual(result['sources'],[])
        choice['field']='invented'
        with patch.object(Budget,'json',return_value=choice):
            result=plan_table_question('Typical waiting time?',InvestigationTools({path}),Budget(),base_url='http://localhost:11436',model='local')
        self.assertEqual(result['failure']['reason'],'unsupported_analysis')

    def test_api_investigates_even_when_first_retrieval_has_no_hits(self):
        import asyncio,httpx
        from local_rag import server
        chat=store.create_chat(title='Investigation regression');store.attach_paths(chat['id'],[self.path])
        replies=[{}, {'evidence_ids':['E1']},
                 {'supported':[0],'answers_question':True,'missing':[]}]
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                return await client.post('/api/query',json={'question':'Why is access delayed?','chat_id':chat['id'],'mode':'ollama'})
        with patch('local_rag.server.ask_verified',return_value={'answer':'No initial hit','sources':[],'intent':'reasoning'}),self.model(replies),patch('local_rag.server.get_ai_status',return_value={'reachable':True,'model_ready':True}):
            response=asyncio.run(send())
        self.assertEqual(response.status_code,200)
        self.assertIn('impersonator',response.json()['answer'])
        self.assertEqual(response.json()['sources'][0]['path'],self.path)
        with store.connect() as conn:
            meta=json.loads(conn.execute("SELECT meta_json FROM chat_messages WHERE chat_id=? AND role='assistant'",(chat['id'],)).fetchone()[0])
        self.assertEqual(meta['execution']['version'],VERSION)

    def test_ui_folder_scope_uses_path_boundaries(self):
        from local_rag.server import _investigation_scope,QueryRequest
        folder=self.root/'selected';folder.mkdir();other=self.root/'selected-other';other.mkdir()
        path=self.file('selected/inside.txt','Allowed evidence')
        outside=self.file('selected-other/outside.txt','Outside evidence')
        self.assertEqual(_investigation_scope(QueryRequest(question='Explain',folder=str(folder)),None),{path})
        self.assertNotIn(outside,_investigation_scope(QueryRequest(question='Explain',folder=str(folder)),None))

    def test_stream_obeys_cancel_and_deadline(self):
        import io,time
        from local_rag.local_ai import _post_json
        for kwargs in [{'deadline':time.monotonic()-1},{'cancelled':lambda:True}]:
            with patch('local_rag.local_ai.request.urlopen',return_value=io.BytesIO(b'{"message":{"content":"sample"},"done":true}\n')):
                with self.assertRaises(TimeoutError):_post_json('http://localhost/api/chat',{'stream':True},**kwargs)

    def test_context_does_not_fill_with_unrelated_source_when_relevant_text_exists(self):
        from local_rag.question_execution import _pack
        items=[evidence_item({'path':'/one.txt'},'The enclosure stays locked during transfer to protect the sensor.'),
               evidence_item({'path':'/two.txt'},'The cafeteria serves lunch beside the entrance.')]
        selected=_pack('Why is the sensor enclosure locked?',items)
        self.assertEqual({item['path'] for item in selected},{'/one.txt'})

    def test_reader_keeps_wrapped_text_and_exact_source_offsets(self):
        paragraph = 'The specimen stays chilled until the receiving clerk\nconfirms that the seal is intact.'
        text = '# Dispatch\n' + paragraph + '\n\n| Route | Duration |\n| North | 40 minutes |'
        path = self.file('dispatch.md', text)
        outcome = InvestigationTools({path}).read({'source': 'S1'})
        paragraph_evidence = next(item for item in outcome.evidence if item['quote'] == paragraph)
        locator = paragraph_evidence['locator']
        self.assertEqual(text[locator['start']:locator['end']], paragraph)
        self.assertTrue(any(item['quote'] == '| North | 40 minutes |' for item in outcome.evidence))

    def test_a_table_note_can_answer_with_its_original_span(self):
        text = '| Tractor | **Checked**; lift capacity falls when the hydraulic oil is cold |'
        path = self.file('equipment.md', text)
        row,note = InvestigationTools({path}).read({'source':'S1'}).evidence
        self.assertEqual(row['quote'], text)
        self.assertEqual(note['quote'], 'lift capacity falls when the hydraulic oil is cold')
        self.assertEqual(note['context'], 'Tractor')
        self.assertEqual(text[note['locator']['start']:note['locator']['end']], note['quote'])

    def test_invalid_selection_cannot_supply_answer(self):
        replies = [{}, {'evidence_ids': ['E999']}, {'evidence_ids': []}]
        with self.model(replies):
            result = execute_question('Why is access delayed?', [{'path': self.path}],
                                      allowed_paths={self.path}, base_url='http://localhost:11435', model='local')
        self.assertTrue(result['abstained'])
        self.assertEqual(result['sources'], [])

    def test_role_changed_paraphrase_is_rejected_even_with_real_source_reference(self):
        item=evidence_item({'path':self.path},'The curator checks the record before the guard moves it.')
        draft=AnswerDraft(claims=[{'text':'The guard checks the record before the curator moves it.','evidence_ids':[item['evidence_id']]}])
        with self.assertRaises(ValueError):bind_claims(draft,[item])

    def test_literal_fragment_cannot_remove_a_condition(self):
        item = evidence_item({'path': self.path}, 'The gate is unlocked only after inspection.')
        draft = AnswerDraft(claims=[{'text': 'The gate is unlocked', 'evidence_ids': [item['evidence_id']]}])
        with self.assertRaises(ValueError):
            bind_claims(draft, [item])

    def test_incomplete_model_answer_does_not_display_related_passages(self):
        text = 'A daily inspection precedes startup.'
        path = self.file('operations.txt', text)
        draft = {'evidence_ids': ['E1']}
        review = {'supported': [0], 'answers_question': False, 'missing': ['shutdown conditions']}
        replies = [{'objective': 'Explain shutdown', 'aspects': ['conditions']}, draft, review]
        with self.model(replies):
            answer = execute_question('Explain the shutdown conditions.', [{'path': path}], allowed_paths={path},
                                      base_url='http://localhost:11435', model='local')
        self.assertTrue(answer['abstained'])
        self.assertIn('couldn’t verify', answer['answer'])
        self.assertNotIn('inspection', answer['answer'])
        self.assertEqual(answer['sources'], [])

    def test_stale_source_capability_cannot_read_replacement_at_same_path(self):
        tools=InvestigationTools({self.path})
        with store.connect() as conn:
            conn.execute("UPDATE files SET source_uid='replacement-identity' WHERE path=?",(self.path,));conn.commit()
        self.assertEqual(tools.read({'source':'S1'}).status,'missing')
        self.assertEqual(tools.read({'source':'S1','refresh':True}).status,'missing')

    def test_ambiguous_find_request_can_route_to_structured_analysis(self):
        import asyncio,httpx
        from local_rag import server
        path=self.file('latencies.csv','Group,Duration\nA,2\nA,10\nB,40\n')
        chat=store.create_chat(title='Objective routing');store.attach_paths(chat['id'],[path])
        replies=[{'kind':'analysis'},
                 {'operation':'mean','field':'Duration','groups':[],'conditions':[{'field':'Group','op':'eq','value':'A'}],'mode':'all','date_field':None},
                 {'faithful':True,'reason':'metric and group retained'}]
        async def send(question):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                return await client.post('/api/query',json={'question':question,'chat_id':chat['id'],'mode':'ollama'})
        with patch('local_rag.server.get_ai_status',return_value={'reachable':True,'model_ready':True}),patch.object(Budget,'json',side_effect=replies):
            response=asyncio.run(send('Find the arithmetic centre of Duration for Group A.'))
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['results'][0]['mean'],'6')
        self.assertEqual(response.json()['intent'],'collection_analysis')
        with patch('local_rag.server.get_ai_status',return_value={'reachable':True,'model_ready':True}),patch.object(Budget,'json',side_effect=AssertionError('exact lookup must not call model')):
            response=asyncio.run(send('find latencies.csv'))
        self.assertEqual(response.status_code,200)
        self.assertEqual([source['path'] for source in response.json()['sources']],[path])

    def test_literal_claim_does_not_attach_extra_unrelated_reference(self):
        first=evidence_item({'path':'/one.txt'},'The enclosure stays locked.')
        second=evidence_item({'path':'/two.txt'},'The cafeteria opens at noon.')
        claims=bind_claims(AnswerDraft(claims=[{'text':'The enclosure stays locked.','evidence_ids':[first['evidence_id'],second['evidence_id']]}]),[first,second])
        self.assertEqual(claims[0]['evidence_ids'],[first['evidence_id']])
        self.assertEqual(claims[0]['source_ids'],[first['source_id']])

    def test_same_statement_from_two_sources_is_shown_once(self):
        from local_rag.grounding import source_cards
        from local_rag.question_execution import _render_statements

        text = 'The device needs two approvals.'
        evidence = [evidence_item({'path': '/one.txt'}, text),
                    evidence_item({'path': '/two.txt'}, text)]
        claims = bind_claims(AnswerDraft(claims=[{'text': text, 'evidence_ids': [
            item['evidence_id'] for item in evidence]}]), evidence)
        cards = source_cards(evidence)
        self.assertEqual(_render_statements('How many approvals does it need?', claims, cards), text)
        self.assertEqual(len(cards), 2)
        self.assertIn('one.txt, two.txt:', _render_statements('Compare the approvals', claims, cards))

    def test_major_lookup_uses_awarded_degree_and_never_substitutes_gpa(self):
        question = 'What major did I graduate from?'
        grades = self.file('grades.txt', 'Overall GPA: 2.81 | Major GPA: 3.12')
        pending = self.file('application.txt', 'She applied for a Bachelor of Arts in History.')
        award = self.file('award.txt', 'The registrar confirms the learner has graduated with\n'
                          '> /\n< he egree of Bachelor of Arts in Urban Planning\n'
                          'Award result recorded by the registrar.', indexed=False)
        hits = [{'path': grades}, {'path': pending}, {'path': award}]
        with patch.object(Budget, 'json', side_effect=AssertionError('No model needed')):
            answer = execute_question(question, hits, allowed_paths={grades, pending, award},
                                      base_url='http://localhost:11435', model='local')
            missing = execute_question(question, hits, allowed_paths={grades, pending},
                                       base_url='http://localhost:11435', model='local')
        self.assertEqual(answer['answer'], 'Your major was **Urban Planning**.')
        self.assertEqual([source['path'] for source in answer['sources']], [award])
        self.assertTrue(missing['abstained'])
        self.assertEqual(missing['sources'], [])

    def test_api_reads_image_pixels_without_model_and_keeps_missing_answer_clean(self):
        import asyncio
        import shutil
        import httpx
        from PIL import Image, ImageDraw, ImageFont
        from local_rag import server

        if not shutil.which('tesseract'):
            self.skipTest('local Tesseract is unavailable')
        try:
            font = ImageFont.truetype('DejaVuSans.ttf', 62)
        except OSError:
            self.skipTest('fixture font is unavailable')
        path = self.root / 'label.png'
        image = Image.new('RGB', (978, 255), 'white')
        ImageDraw.Draw(image).text((44, 82), 'Calibration window: 18', font=font, fill='black')
        image.save(path)
        store.register_stub({'path': str(path), 'name': path.name, 'kind': 'image', 'status': 'active'})
        with store.connect() as conn:
            conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)', (
                str(path), 'File: label.png\nType: image\nTime: unknown\nCountry: unknown', 'image'))
            conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,1,?,?)', (
                str(path), 'Visual scene tags (inferred, not verified): monitor (80%)', 'image'))
            conn.commit()
        chat = store.create_chat(title='Image text verification')
        store.attach_paths(chat['id'], [str(path)])

        async def query(question, mode):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://test') as client:
                response = await client.post('/api/query', json={'question': question, 'mode': mode, 'chat_id': chat['id']})
                self.assertEqual(response.status_code, 200)
                return response.json()

        with patch.dict('os.environ', {'SHELF_ENABLE_RAPIDOCR': '0'}), \
                patch('local_rag.server.get_ai_status', return_value={'reachable': False}), \
                patch.object(Budget, 'json', side_effect=AssertionError('No model call is needed')):
            field = asyncio.run(query('Could you tell me the calibration window printed in label.png?', 'local'))
            transcript = asyncio.run(query('What does label.png say?', 'ollama'))
            missing = asyncio.run(query('What is the validation code in label.png?', 'ollama'))
        self.assertEqual(field['answer'], 'The calibration window is **18**.')
        self.assertEqual(field['evidence'][0]['locator']['offset_scope'], 'on_demand_native')
        self.assertEqual([source['path'] for source in field['sources']], [str(path)])
        self.assertEqual(transcript['answer'], 'Calibration window: 18')
        self.assertFalse(transcript['llm_used'])
        self.assertTrue(missing['abstained'])
        self.assertEqual(missing['sources'], [])
        self.assertLess(len(missing['answer']), 100)
        self.assertIn('couldn’t verify', missing['answer'])

    def test_known_stale_index_and_request_cache_refresh_on_original_changes(self):
        path=Path(self.path)
        with store.connect() as conn:
            conn.execute('UPDATE files SET mtime_ns=? WHERE path=?',(path.stat().st_mtime_ns,self.path));conn.commit()
        tools=InvestigationTools({self.path});tools.read({'source':'S1'})
        path.write_text('The updated procedure requires a signed supervisor approval.')
        updated=tools.read({'source':'S1'})
        self.assertIn('updated procedure',updated.evidence[0]['quote'])
        self.assertEqual(updated.evidence[0]['locator']['offset_scope'],'on_demand_native')

    def test_on_demand_read_rejects_symlink_to_other_indexed_chat(self):
        other=self.file('other.txt','Private outside-chat contents')
        tools=InvestigationTools({self.path})
        Path(self.path).unlink();Path(self.path).symlink_to(other)
        self.assertEqual(tools.read({'source':'S1','refresh':True}).status,'denied')

    def test_direct_extraction_uses_folder_boundary_before_retrieval(self):
        import asyncio,httpx
        from local_rag import server
        (self.root/'selected').mkdir();(self.root/'selected-other').mkdir()
        inside=self.file('selected/notes.txt','Reference code: IN-141')
        outside=self.file('selected-other/notes.txt','Reference code: OUT-933')
        chat=store.create_chat(title='Filtered direct answer');store.attach_paths(chat['id'],[inside,outside])
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app),base_url='http://test') as client:
                return await client.post('/api/query',json={'question':'What is the reference code?','chat_id':chat['id'],'folder':str(self.root/'selected'),'mode':'local'})
        with patch('local_rag.server.get_ai_status',return_value={'reachable':False}):response=asyncio.run(send())
        self.assertEqual(response.status_code,200)
        self.assertIn('IN-141',response.json()['answer'])
        self.assertNotIn('OUT-933',response.json()['answer'])
        self.assertEqual([s['path'] for s in response.json()['sources']],[inside])


if __name__=='__main__':unittest.main()
