import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from extraction.math_ocr import MODEL, MathOCR


class MathOCRTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'formula.png'
        self.data = b'\x89PNG\r\n\x1a\nimage-fixture'
        self.path.write_bytes(self.data)
        self.mock = patch('extraction.math_ocr.http.client.HTTPConnection')
        self.connection = self.mock.start()
        self.addCleanup(self.mock.stop)
        self.response = MagicMock(status=200)
        self.connection.return_value.getresponse.return_value = self.response

    def reply(self, body, **kwargs):
        self.response.read.return_value = json.dumps(
            dict(response=body, done=True, **kwargs)).encode()

    def test_exact_latex_image_only_and_metadata(self):
        latex = '  \\[x = \\frac{1}{2}\\] \n'
        raw = json.dumps({'latex': latex, 'uncertainty': ''})
        self.reply(raw)
        metadata = dict(page=0, bbox=[1, 2, 3, 4], context={'text': 'SECRET'},
                        provenance={'source': 'document.pdf'})
        result = MathOCR().recognize(self.path, **metadata)
        self.assertEqual(result['latex'], latex)
        self.assertEqual(result['raw_model_response'], raw)
        self.assertEqual(result['raw_response'], self.response.read.return_value.decode())
        self.assertFalse(result['verified'])
        self.assertEqual(result['status'], 'unverified')
        for key, value in metadata.items():
            self.assertEqual(result[key], value)
        payload = json.loads(self.connection.return_value.request.call_args.args[2])
        self.assertNotIn('SECRET', json.dumps(payload))
        self.assertEqual(base64.b64decode(payload['images'][0]), self.data)
        self.assertEqual(payload['model'], MODEL)
        self.assertEqual(payload['keep_alive'], 0)
        self.connection.assert_called_once_with('127.0.0.1', 11434, timeout=120)
        json.dumps(result)

    def test_reject_remote_and_ambiguous_endpoints(self):
        for url in ['https://localhost/api/generate', 'http://example.com/api/generate',
                    'http://127.1/api/generate', 'http://localhost.evil/api/generate',
                    'http://user@localhost/api/generate', 'http://localhost/api/chat',
                    'http://localhost/api/generate?x=1', 'http://localhost/api/generate#x',
                    'http://0.0.0.0/api/generate', 'http://localhost:99999/api/generate']:
            with self.subTest(url=url), self.assertRaises(ValueError):
                MathOCR(url)
        self.connection.assert_not_called()

    def test_localhost_is_pinned_and_ipv6_allowed(self):
        self.assertEqual(MathOCR('http://localhost:1234/api/generate').host, '127.0.0.1')
        self.assertEqual(MathOCR('http://[::1]:11434/api/generate').host, '::1')

    def test_timeout_validation(self):
        for value in [0, -1, float('inf'), float('nan'), True, '120']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                MathOCR(timeout=value)

    def test_bad_image_or_missing_file_never_connects(self):
        self.path.write_text('not an image')
        self.assertEqual(MathOCR().recognize(self.path)['status'], 'error')
        self.path.unlink()
        self.assertEqual(MathOCR().recognize(self.path)['status'], 'error')
        self.connection.assert_not_called()

    def test_http_errors_and_redirects_not_followed(self):
        for status in [302, 404, 500]:
            self.response.status = status
            self.response.read.return_value = b'{"error":"missing model"}'
            result = MathOCR().recognize(self.path)
            self.assertEqual(result['status'], 'error')
            self.assertIn('missing model', result['raw_response'])
            self.assertIsNone(result['latex'])

    def test_malformed_schema_no_text_fallback(self):
        for raw in ['x=2', '{}', '[]', '{"latex":2,"uncertainty":""}',
                    '{"latex":"x","uncertainty":"","confidence":1}']:
            self.reply(raw)
            result = MathOCR().recognize(self.path)
            self.assertEqual(result['status'], 'error')
            self.assertEqual(result['raw_model_response'], raw)

    def test_unreadable_and_uncertainty(self):
        self.reply(json.dumps({'latex': '', 'uncertainty': 'Symbols unreadable'}))
        result = MathOCR().recognize(self.path)
        self.assertEqual(result['status'], 'unreadable')
        self.assertEqual(result['model_uncertainty'], 'Symbols unreadable')

    def test_truncation_preserves_candidate_but_errors(self):
        self.reply(json.dumps({'latex': 'x', 'uncertainty': ''}), done_reason='length')
        result = MathOCR().recognize(self.path)
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['latex'], 'x')
        self.assertFalse(result['verified'])

    def test_timeout_is_structured_and_closes_connection(self):
        self.connection.return_value.getresponse.side_effect = TimeoutError('timed out')
        result = MathOCR(timeout=1).recognize(self.path)
        self.assertEqual(result['error']['type'], 'TimeoutError')
        self.connection.return_value.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
