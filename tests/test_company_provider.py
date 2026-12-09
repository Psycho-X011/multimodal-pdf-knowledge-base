import json
import os
import traceback
import unittest
from unittest.mock import patch

import httpx

from llm.company_provider import CompanyProvider, CompanyProviderError
from llm.llm_factory import create_llm_provider


class CompanyProviderTests(unittest.TestCase):
    def provider(self, handler):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = CompanyProvider("https://company.invalid/v1", "secret-key",
                                   "qa-model", 12, http_client=client)
        self.addCleanup(provider.close)
        return provider

    @staticmethod
    def reply(message=None):
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "qa-model", "choices": [{"index": 0,
                "finish_reason": "stop", "message": message or {
                    "role": "assistant", "content": "Mock answer"}}]})

    def test_generate_configuration_and_close(self):
        def handler(request):
            self.assertEqual(str(request.url), "https://company.invalid/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer secret-key")
            self.assertEqual(request.extensions["timeout"]["read"], 12)
            body = json.loads(request.content)
            self.assertEqual(body["model"], "qa-model")
            self.assertNotIn("tools", body)
            return self.reply()
        provider = self.provider(handler)
        self.assertEqual(provider.generate("Synthetic question"), "Mock answer")
        provider.close()
        self.assertTrue(provider.client.is_closed())

    def test_tool_roundtrip_and_input_unchanged(self):
        calls = [{"id": "call-1", "type": "function", "function": {
            "name": "lookup", "arguments": '{"query":"synthetic"}'}}]
        bodies = []
        def handler(request):
            bodies.append(json.loads(request.content))
            return self.reply({"role": "assistant", "content": None,
                               "tool_calls": calls}) if len(bodies) == 1 else self.reply()
        provider = self.provider(handler)
        tools = [{"type": "function", "function": {"name": "lookup",
                  "parameters": {"type": "object", "properties": {}}}}]
        response = provider.chat_with_tools([], tools)
        self.assertEqual(response.tool_calls[0].function.name, "lookup")
        result = {"role": "tool", "tool_name": "lookup", "content": "synthetic"}
        provider.chat_with_tools([response, result], tools)
        self.assertEqual(bodies[1]["messages"][1], {
            "role": "tool", "tool_call_id": "call-1", "content": "synthetic"})
        self.assertEqual(result["tool_name"], "lookup")
        self.assertEqual(bodies[0]["tools"], tools)

    def test_streaming(self):
        def handler(request):
            self.assertTrue(json.loads(request.content)["stream"])
            events = [{"choices": [{"index": 0, "delta": delta}]} for delta in
                      ({"role": "assistant"}, {"content": "Hello"}, {"content": " world"})]
            events.append({"choices": []})
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text="".join("data: " + json.dumps(e) + "\n\n" for e in events)
                                  + "data: [DONE]\n\n")
        self.assertEqual(list(self.provider(handler).stream_generate("Synthetic")),
                         ["Hello", " world"])

    def test_sanitized_errors_for_normal_and_streaming_requests(self):
        for status in (401, 403, 429, 500):
            for streaming in (False, True):
                with self.subTest(status=status, streaming=streaming):
                    provider = self.provider(lambda request: httpx.Response(
                        status, text="private-body secret-key"))
                    with self.assertRaises(CompanyProviderError) as caught:
                        if streaming:
                            list(provider.stream_generate("Synthetic"))
                        else:
                            provider.generate("Synthetic")
                    self.assertIn(str(status), str(caught.exception))
                    rendered = "".join(traceback.format_exception(caught.exception))
                    self.assertNotIn("private-body", rendered)
                    self.assertNotIn("secret-key", rendered)

    def test_transport_timeout_and_malformed_response(self):
        def timeout(request):
            raise httpx.ReadTimeout("private-body secret-key", request=request)
        for handler in (timeout, lambda request: httpx.Response(200, text="private-body"),
                        lambda request: httpx.Response(200, json={"choices": []})):
            with self.assertRaises(CompanyProviderError) as caught:
                self.provider(handler).generate("Synthetic")
            self.assertNotIn("private-body", str(caught.exception))
            self.assertNotIn("secret-key", str(caught.exception))

    def test_stream_failure_and_cancellation_close_response(self):
        class Stream(httpx.SyncByteStream):
            closed = False

            def __iter__(self):
                yield b'data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'
                raise httpx.ReadError("private-body secret-key")

            def close(self):
                self.closed = True

        for cancel in (False, True):
            stream = Stream()
            provider = self.provider(lambda request: httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=stream))
            output = provider.stream_generate("Synthetic")
            self.assertEqual(next(output), "Hello")
            if cancel:
                output.close()
            else:
                with self.assertRaises(CompanyProviderError) as caught:
                    next(output)
                self.assertEqual(str(caught.exception), "Company LLM request failed.")
            self.assertTrue(stream.closed)

    def test_invalid_configuration(self):
        for changes in ({"timeout": "bad"}, {"timeout": 0}, {"timeout": "nan"},
                        {"timeout": "inf"}, {"model": ""}, {"api_key": " "},
                        {"base_url": ""}, {"base_url": "https://user:secret@host/v1"}):
            config = dict(base_url="https://company.invalid/v1", api_key="test", model="test")
            config.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                CompanyProvider(**config)

    @patch.dict(os.environ, {}, clear=True)
    def test_factory_default_and_analysis_guard(self):
        with patch("llm.llm_factory.OllamaProvider") as ollama:
            self.assertIs(create_llm_provider(), ollama.return_value)
        with patch.dict(os.environ, {"ANALYSIS_LLM_PROVIDER": "company"}):
            with self.assertRaises(ValueError):
                create_llm_provider()

    @patch.dict(os.environ, {"MCP_LLM_PROVIDER": "company",
        "COMPANY_LLM_BASE_URL": "https://company.invalid/v1",
        "COMPANY_LLM_MODEL": "qa", "COMPANY_LLM_TIMEOUT": "7",
        "COMPANY_LLM_API_KEY": "environment-key"}, clear=True)
    def test_factory_company_configuration(self):
        provider = create_llm_provider("MCP_LLM_PROVIDER")
        self.addCleanup(provider.close)
        self.assertEqual(provider.client.api_key, "environment-key")
        self.assertEqual(provider.client.timeout, 7)
        self.assertEqual(provider.model, "qa")


if __name__ == "__main__":
    unittest.main()
