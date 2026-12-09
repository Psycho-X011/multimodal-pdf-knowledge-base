"""OpenAI-compatible provider for company QA (never document analysis)."""

import math
import os
from collections.abc import Iterator

import httpx
from openai import APIStatusError, APITimeoutError, OpenAI

from llm.base import BaseLLMProvider


class CompanyProviderError(RuntimeError):
    """Public error containing no server payload, credentials, or request data."""


class CompanyProvider(BaseLLMProvider):
    def __init__(self, base_url, api_key=None, model=None, timeout=60.0, *,
                 http_client=None):
        api_key = api_key or os.getenv("COMPANY_LLM_API_KEY")
        try:
            url = httpx.URL(base_url)
            valid_url = (url.scheme in ("http", "https") and bool(url.host)
                         and not url.userinfo and not url.query and not url.fragment)
            timeout = float(timeout)
            valid = (valid_url and isinstance(model, str) and bool(model.strip())
                     and isinstance(api_key, str) and bool(api_key.strip())
                     and math.isfinite(timeout) and timeout > 0)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Invalid company LLM configuration.") from None
        self.model = model.strip()
        self.client = OpenAI(base_url=base_url, api_key=api_key,
                             timeout=timeout, max_retries=0,
                             http_client=http_client)

    @staticmethod
    def _error(error):
        if isinstance(error, APITimeoutError):
            return CompanyProviderError("Company LLM request timed out.")
        if isinstance(error, APIStatusError):
            return CompanyProviderError(
                f"Company LLM request failed (HTTP {error.status_code})."
            )
        return CompanyProviderError("Company LLM request failed.")

    @staticmethod
    def _messages(messages):
        """Translate the MCP/Ollama tool-result convention without mutating input."""
        result = []
        pending = []
        for original in messages:
            message = (original.model_dump(exclude_none=True)
                       if hasattr(original, "model_dump") else dict(original))
            if message.get("role") == "assistant":
                pending.extend(message.get("tool_calls") or [])
            if message.get("role") == "tool":
                name = message.pop("tool_name", None)
                call_id = message.get("tool_call_id")
                match = next((call for call in pending
                              if (call.get("id") == call_id if call_id else
                                  call.get("function", {}).get("name") == name)), None)
                if match is not None:
                    message["tool_call_id"] = match["id"]
                    pending.remove(match)
                elif not call_id:
                    raise ValueError("Tool result has no matching tool call.")
            result.append(message)
        return result

    def generate(self, prompt: str) -> str:
        return self.chat_with_tools([{"role": "user", "content": prompt}], []).content or ""

    def chat_with_tools(self, messages: list, tools: list):
        try:
            options = {"tools": tools} if tools else {}
            response = self.client.chat.completions.create(
                model=self.model, messages=self._messages(messages), **options)
            return response.choices[0].message
        except Exception as error:
            raise self._error(error) from None

    def stream_generate(self, prompt: str) -> Iterator[str]:
        """Yield text deltas, closing the HTTP stream on completion or cancellation."""
        try:
            with self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}],
                stream=True,
            ) as stream:
                for chunk in stream:
                    if chunk.choices:
                        content = chunk.choices[0].delta.content
                        if content:
                            yield content
        except Exception as error:
            raise self._error(error) from None

    def close(self):
        self.client.close()
