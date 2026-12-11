"""Previously unseen fields, long Office documents and late sheet/slide evidence."""
import tempfile
import unittest
from pathlib import Path
from local_rag.content_inspect import extraction_direct_answer
from local_rag.extract import _extract_docx, _extract_xlsx, _extract_pptx


class ContentCoverageTests(unittest.TestCase):
    def test_identifier_does_not_use_unrelated_first_number(self):
        hits = [{'text':'Invoice No: IN900001\nContract reference: CR720091\n', 'name':'terms.txt'}]
        answer = extraction_direct_answer('What is the contract reference?',hits)
        self.assertIn('CR720091',answer or '')
        self.assertNotIn('IN900001',answer or '')

    def test_missing_expiry_is_not_another_date(self):
        hits = [{'text':'Date of issue: 12 MAY 2021\nAppointment: 30 MAY 2027\n', 'name':'record.txt'}]
        self.assertIsNone(extraction_direct_answer('When does it expire?',hits))

    def test_missing_identifier_is_not_another_identifier(self):
        hits = [{'text':'Invoice number: IN900001\nThis document has no contract reference.\n', 'name':'record.txt'}]
        self.assertIsNone(extraction_direct_answer('What is the contract reference?',hits))

    def test_all_sheets_rows_inline_strings_and_anchors(self):
        from openpyxl import Workbook
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'long.xlsx'; book=Workbook(); book.active.title='First'
            book.active.append(['Value'])
            for i in range(450): book.active.append([i])
            for i in range(12): book.create_sheet(f'Department {i}').append(['Late evidence'])
            book.save(path); book.close()
            result=_extract_xlsx(path)
            self.assertIn('A451:449',result.text)
            self.assertIn('Sheet Department 11: A1:Late evidence',result.text)

    def test_docx_final_section_after_old_character_cap(self):
        from docx import Document
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'long.docx'; doc=Document()
            doc.add_paragraph('ordinary body '*17000)
            doc.add_paragraph('Final retention requirement: seventy three days.')
            doc.save(path)
            self.assertIn('seventy three days',_extract_docx(path).text)

    def test_slide_order_and_evidence_after_slide_80(self):
        from pptx import Presentation
        from pptx.util import Inches
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'long.pptx'; deck=Presentation()
            for i in range(82):
                slide=deck.slides.add_slide(deck.slide_layouts[6])
                slide.shapes.add_textbox(Inches(1),Inches(1),Inches(6),Inches(1)).text=f'Finding sequence {i+1}'
            deck.save(path)
            result=_extract_pptx(path)
            self.assertIn('Slide 82: Finding sequence 82',result.text)
            self.assertLess(result.text.index('Slide 2:'),result.text.index('Slide 10:'))

    def test_generic_field_returns_full_labeled_line(self):
        hits=[{'name':'memo.txt','text':'Project title: Community Archive Record Retention and Access Review\n'}]
        answer=extraction_direct_answer('What is the project title?',hits)
        self.assertIn('Community Archive Record Retention and Access Review',answer or '')

    def test_generic_label_value_can_be_next_paragraph(self):
        hits=[{'name':'terms.docx','text':'The agreed quantity :\n\n28 units\n'}]
        self.assertIn('28 units',extraction_direct_answer('What is the The agreed quantity?',hits) or '')

    def test_summary_and_comparison_do_not_lose_earlier_facts(self):
        from local_rag.answer_format import organize_answer
        result=organize_answer('Based on the documents, A requires 31 days. B requires 60 days.',
                               question='Compare these documents',sources=[{'name':'A.txt'},{'name':'B.txt'}])
        self.assertIn('31',result)
        self.assertIn('60',result)

    def test_amount_and_email_match_requested_field(self):
        hits=[{'name':'terms.txt','text':'Salary cost: USD 2000\nTermination cost: USD 500\nPersonal email: private@example.invalid\nEmployer email: office@example.invalid\n'}]
        amount=extraction_direct_answer('What is the termination cost?',hits)
        email=extraction_direct_answer('What is the employer email?',hits)
        self.assertIn('500',amount or '')
        self.assertNotIn('2000',amount or '')
        self.assertIn('office@example.invalid',email or '')
        self.assertNotIn('private@example.invalid',email or '')

    def test_excel_format_currency_percentage_and_identifier_preserved(self):
        from openpyxl import Workbook
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'formats.xlsx';book=Workbook();sheet=book.active
            sheet.append(['ID','Amount','Ratio']);sheet.append([1,42,.5])
            sheet['A2'].number_format='0000';sheet['B2'].number_format='[$USD-409]0.00';sheet['C2'].number_format='0%'
            book.save(path);book.close()
            text=_extract_xlsx(path).text
            self.assertIn('A2:0001',text)
            self.assertIn('B2:USD 42',text)
            self.assertIn('C2:50.0%',text)

    def test_pptx_paragraphs_keep_generic_labeled_values_extractable(self):
        from pptx import Presentation
        from pptx.util import Inches
        from local_rag.content_inspect import _value_near_label
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'labels.pptx';book=Presentation();slide=book.slides.add_slide(book.slide_layouts[6])
            slide.shapes.add_textbox(Inches(1),Inches(1),Inches(7),Inches(4)).text='Instrument checks\nMode setting: low power\nReview owner: Field team'
            book.save(path);text=_extract_pptx(path).text
            self.assertIn('\nMode setting:',text)
            self.assertEqual(_value_near_label(text,'mode setting'),'low power')
            self.assertEqual(_value_near_label('Slide 1: Mode setting: low power','mode setting'),'low power')

    def test_fast_document_profile_skips_deep_parser_and_invalidates_policy_revision(self):
        from unittest.mock import patch
        from pptx import Presentation
        from pptx.util import Inches
        from local_rag.extract import extract,Extracted
        from local_rag.ops.limits import extraction_revision
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'profile.pptx';book=Presentation();slide=book.slides.add_slide(book.slide_layouts[6])
            slide.shapes.add_textbox(Inches(1),Inches(1),Inches(5),Inches(2)).text='Native field: retained';book.save(path)
            with patch.dict('os.environ',{'SHELF_FAST_INDEX':'1','SHELF_ENABLE_DOCLING':'0'}),patch('local_rag.extract._try_docling',side_effect=AssertionError('fast path must not instantiate Docling')):
                result=extract(path);fast_revision=extraction_revision(path)
                self.assertIn('Native field: retained',result.text)
                self.assertEqual(result.enrichment['extractor'],'native')
            with patch.dict('os.environ',{'SHELF_FAST_INDEX':'1','SHELF_ENABLE_DOCLING':'1'}),patch('local_rag.extract._try_docling',return_value=Extracted(kind='pptx',text='explicit deep result')) as deep:
                result=extract(path);self.assertEqual(result.text,'explicit deep result');deep.assert_called_once()
                self.assertNotEqual(fast_revision,extraction_revision(path))
