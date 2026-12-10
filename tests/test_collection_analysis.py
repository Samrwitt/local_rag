"""Complete collection analysis via actual files and query API."""
import asyncio
import csv
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from local_rag import store
from local_rag.collection_analysis import AnalysisPlan, analyze, try_question
from local_rag.crawl.config import CrawlConfig


class CollectionAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = [patch('local_rag.store.sqlite_store.INDEX_PATH', self.root / 'index.sqlite'),
                        patch('local_rag.crawl.config.load_crawl_config', return_value=CrawlConfig(authorized_roots=[str(self.root)]))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def table(self, name, rows):
        path = self.root / name
        with path.open('w', newline='') as f:
            csv.writer(f).writerows(rows)
        store.register_stub({'path': str(path), 'name': path.name, 'kind': 'text', 'status': 'active'})
        return str(path)

    def test_all_35_files_no_top_k_and_duplicate_copy(self):
        paths = {self.table(f'result-{i}.csv', [['Student', 'Score'], [f'Student {i}', str(i)]]) for i in range(35)}
        copy = self.root / 'copy.csv'
        shutil.copyfile(sorted(paths)[0], copy)
        store.register_stub({'path': str(copy), 'name': copy.name, 'kind': 'text', 'status': 'active'})
        paths.add(str(copy))
        result = analyze(AnalysisPlan(operation='statistics', field='Score'), allowed_paths=paths)
        self.assertEqual(result['results'][0]['sum'], '595')
        self.assertEqual(result['results'][0]['mean'], '17')
        self.assertEqual(len(result['sources']), 35)
        self.assertEqual(len(result['coverage']['duplicate_files']), 1)
        self.assertTrue(result['complete'])
        self.assertEqual(analyze(AnalysisPlan(operation='sum', field='Score'), allowed_paths=paths)['coverage']['cache_hits'], 36)

    def test_missing_invalid_and_currency_partition(self):
        path = self.table('values.csv', [['Measure', 'Currency'], ['1.20', 'USD'], ['2.30', 'USD'], ['4', 'EUR'], ['', 'USD'], ['1,23', 'USD']])
        result = analyze(AnalysisPlan(operation='sum', field='Measure'), allowed_paths={path})
        self.assertFalse(result['complete'])
        self.assertEqual(result['coverage']['missing_values'], 1)
        self.assertEqual(result['coverage']['invalid_values'], 1)
        self.assertEqual({r['unit_columns']['currency']:r['sum'] for r in result['results']}, {'USD':'3.50', 'EUR':'4'})

    def test_record_keys_detect_conflicts(self):
        path = self.table('records.csv', [['Code', 'Value'], ['A', '3'], ['A', '3'], ['A', '9']])
        result = analyze(AnalysisPlan(operation='sum', field='Value', record_keys=['Code']), allowed_paths={path})
        self.assertEqual(result['results'][0]['sum'], '3')
        self.assertEqual(result['coverage']['duplicate_records'], 2)
        self.assertEqual(result['coverage']['conflicting_records'], 1)
        self.assertFalse(result['complete'])

    def test_scope_and_changed_cache(self):
        path = self.table('included.csv', [['Value'], ['3']])
        self.table('private.csv', [['Value'], ['999']])
        self.assertEqual(analyze(AnalysisPlan(operation='sum', field='Value'), allowed_paths={path})['results'][0]['sum'], '3')
        Path(path).write_text('Value\n7\n')
        changed = analyze(AnalysisPlan(operation='sum', field='Value'), allowed_paths={path})
        self.assertEqual(changed['results'][0]['sum'], '7')
        self.assertEqual(changed['coverage']['cache_hits'], 0)

    def test_natural_question_actual_schema(self):
        path = self.table('scores.csv', [['Department', 'Score'], ['History', '87'], ['History', '93']])
        result = try_question('calculate average score across these spreadsheets by department', allowed_paths={path})
        self.assertEqual(result['results'][0]['mean'], '90')
        self.assertEqual(result['results'][0]['group'], ['History'])

    def test_summary_covers_all_chunks_and_files(self):
        paths = []
        for i in range(25):
            path = self.table(f'note{i}.txt', [['unused']])
            paths.append(path)
            with store.connect() as conn:
                conn.execute('INSERT INTO chunks(path,ordinal,text,kind) VALUES (?,0,?,?)', (path, f'Finding number {i}: independent evidence.', 'text'))
                conn.commit()
        result = analyze(AnalysisPlan(operation='compare'), allowed_paths=set(paths))
        self.assertEqual(len(result['results']), 25)
        self.assertEqual(result['coverage']['processed_files'], 25)
        self.assertTrue(result['complete'])

    def test_cancelled_coverage_not_complete(self):
        path = self.table('data.csv', [['Value'], ['1']])
        result = analyze(AnalysisPlan(operation='sum', field='Value'), allowed_paths={path}, cancelled=lambda: True)
        self.assertFalse(result['complete'])
        self.assertTrue(result['coverage']['cancelled'])

    def test_query_api_calculates_instead_of_filename_list(self):
        import httpx
        from local_rag import server
        path = self.table('results.csv', [['Score'], ['70'], ['90']])
        chat = store.create_chat(title='Analysis')
        store.attach_paths(chat['id'], [path])
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://test') as client:
                return await client.post('/api/query', json={'question':'average score across all files', 'chat_id':chat['id'], 'mode':'local'})
        with patch('local_rag.server.ask_verified') as retrieval:
            response = asyncio.run(send())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn('80', response.json()['answer'])
        self.assertEqual(response.json()['intent'], 'collection_analysis')
        self.assertEqual(response.json()['sources'][0]['path'], path)
        retrieval.assert_not_called()

    def test_misspelled_metric_and_followup_keep_schema_context(self):
        path=self.table('values.csv',[['Department','Score'],['Research','80'],['Research','100']])
        result=try_question('avrage scroes across all spreadsheets',allowed_paths={path})
        self.assertEqual(result['results'][0]['mean'],'90')
        followup=try_question('what about median?',allowed_paths={path},previous_plan=result['plan'])
        self.assertEqual(followup['results'][0]['median'],'90')

    def test_statistics_and_scientific_notation(self):
        path=self.table('measurements.csv',[['Measure'],['.5'],['1.5'],['2.5']])
        result=analyze(AnalysisPlan(operation='statistics',field='Measure'),allowed_paths={path})
        self.assertEqual(result['results'][0]['mean'],'1.5')
        self.assertEqual(result['results'][0]['sample_variance'],'1.00')
        from local_rag.collection_analysis import number
        self.assertEqual(str(number('1e-9')[0]),'1E-9')

    def test_synthesis_never_silently_drops_collection_members(self):
        from local_rag.collection_analysis import synthesize_evidence
        report={'calculated':False,'results':[{'name':f'{i}.txt','excerpts':[{'text':'large evidence '*200}]} for i in range(35)],
                'answer':'Evidence overview','coverage':{'processed_files':35,'selected_files':35}}
        with patch('local_rag.local_ai.call_local_ai') as model:
            result=synthesize_evidence(report,'summarize all files',base_url='http://127.0.0.1:11435',model='qwen3.5:0.8b')
        model.assert_not_called()
        self.assertEqual(result['coverage']['processed_files'],35)
        self.assertEqual(result['synthesis_status'],'evidence_exceeds_verified_context')

    def test_numeric_labels_in_written_documents_are_domain_independent(self):
        paths=set()
        for i in range(3):
            path=self.root/f'lab-{i}.txt'
            path.write_text(f'Sample identifier: S{i}\nObserved mass: {i+1}.25 g\n')
            store.register_stub({'path':str(path),'name':path.name,'kind':'text','status':'active'})
            paths.add(str(path))
        result=analyze(AnalysisPlan(operation='sum',field='Observed mass',record_keys=['Sample identifier']),allowed_paths=paths)
        self.assertEqual(result['results'][0]['sum'],'6.75')
        self.assertEqual(result['results'][0]['unit'],'g')
        self.assertTrue(result['complete'])

    def test_ambiguous_prose_totals_do_not_silently_double_count(self):
        path=self.root/'ambiguous.txt';path.write_text('Total: 20 USD\nTotal: 20 USD\n')
        store.register_stub({'path':str(path),'name':path.name,'kind':'text','status':'active'})
        result=analyze(AnalysisPlan(operation='sum',field='Total'),allowed_paths={str(path)})
        self.assertFalse(result['complete'])
        self.assertFalse(result['results'])
        self.assertIn('record key',result['coverage']['excluded_files'][0]['reason'])

    def test_best_entities_use_exact_numeric_metric_and_show_source_once(self):
        path=self.table('marks.csv',[['Student','Score'],['Alice','72'],['Bob','94']])
        result=try_question('Which students performed best?',allowed_paths={path})
        self.assertEqual(result['results'][0]['group'],['Bob'])
        self.assertEqual(result['results'][0]['max'],'94')
        self.assertEqual(len(result['sources']),1)
        self.assertEqual(len(result['evidence']),2)
        self.assertEqual(len(result['sources'][0]['anchors']),2)

    def test_explicit_sheet_and_header_selection_with_missing_formula_cache(self):
        from openpyxl import Workbook
        path=self.root/'measurements.xlsx';book=Workbook();sheet=book.active;sheet.title='Measurements'
        sheet.append(['Project title']);sheet.append(['Sensor','Value']);sheet.append(['A',10]);sheet.append(['B',20]);sheet.append(['C','=SUM(B3:B4)'])
        book.save(path);book.close()
        store.register_stub({'path':str(path),'name':path.name,'kind':'xlsx','status':'active'})
        result=analyze(AnalysisPlan(operation='sum',field='Value',header_row=2,sheet='measurements'),allowed_paths={str(path)})
        self.assertEqual(result['results'][0]['sum'],'30')
        self.assertEqual(result['coverage']['missing_values'],1)
        self.assertFalse(result['complete'])
        self.assertEqual(result['sources'][0]['anchors'],['Measurements!B3','Measurements!B4'])
