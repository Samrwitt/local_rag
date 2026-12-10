"""Local model configuration must not bypass external-transfer consent."""
import unittest
from unittest.mock import patch
from local_rag.inference_access import validate_inference_url
from local_rag.local_ai import call_local_ai
from local_rag.answer import call_llm


class InferenceAccessTests(unittest.TestCase):
    def test_loopback_urls_need_no_external_consent(self):
        with patch('local_rag.permissions.load_permissions', return_value={'external_llm': False}):
            for url in ['http://localhost:11435/v1', 'http://127.0.0.1:11434', 'http://[::1]:11434']:
                validate_inference_url(url)

    def test_nonlocal_urls_require_consent(self):
        with patch('local_rag.permissions.load_permissions', return_value={'external_llm': False}):
            for url in ['https://example.invalid/v1', 'http://192.168.1.2:11434', 'http://localhost.example.invalid']:
                with self.assertRaises(PermissionError):
                    validate_inference_url(url)

    def test_explicit_opt_in_allows_remote(self):
        with patch('local_rag.permissions.load_permissions', return_value={'external_llm': True}):
            validate_inference_url('https://example.invalid/v1')

    def test_invalid_endpoint_is_rejected_even_with_consent(self):
        with patch('local_rag.permissions.load_permissions', return_value={'external_llm': True}):
            for url in ['file:///tmp/private', 'http://user:secret@localhost', 'https://']:
                with self.assertRaises(ValueError):
                    validate_inference_url(url)

    def test_native_helper_blocks_before_payload_or_network(self):
        with patch('local_rag.permissions.load_permissions', return_value={'external_llm': False}), patch(
            'local_rag.local_ai._post_json') as post, patch('local_rag.local_ai.build_chat_payload') as build:
            result = call_local_ai('private question', [], base_url='https://example.invalid/v1')
        self.assertFalse(result['ok'])
        post.assert_not_called()
        build.assert_not_called()

    def test_compatible_helper_blocks_before_network(self):
        with patch('local_rag.permissions.load_permissions', return_value={'external_llm': False}), patch(
            'local_rag.answer.request.urlopen') as post:
            with self.assertRaises(PermissionError):
                call_llm('https://example.invalid/v1', 'model', '', {'messages': []})
        post.assert_not_called()

    def test_query_api_blocks_remote_before_runtime_setup(self):
        import asyncio
        import httpx
        from local_rag import server
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://test') as client:
                return await client.post('/api/query', json={'question': 'find notes', 'mode': 'ollama', 'llm_base_url': 'https://example.invalid/v1'})
        with patch('local_rag.permissions.load_permissions', return_value={'external_llm': False}), patch(
            'local_rag.server.ask_verified', return_value={'sources': [], 'answer': 'No match'}), patch(
            'local_rag.server.get_ai_status') as status:
            response = asyncio.run(send())
        self.assertEqual(response.status_code, 403)
        status.assert_not_called()
