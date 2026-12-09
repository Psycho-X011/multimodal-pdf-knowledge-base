from collections.abc import Iterator

import ollama

from llm.base import BaseLLMProvider


class OllamaProvider(BaseLLMProvider):

    def __init__(
        self,
        model="qwen2.5vl:7b",
        host=None
    ):

        self.model = model

        if host:
            self.client = ollama.Client(host=host)
        else:
            self.client = ollama.Client()

    def generate(self, prompt: str) -> str:

        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.message.content or ""

    def stream_generate(self, prompt: str) -> Iterator[str]:
        """Yield Ollama text deltas when the local client supports streaming.

        The SDK returns an iterator for ``stream=True``.  Keeping the call in
        this generator means a caller can cancel it by closing the generator;
        the SDK iterator is then closed as well when it exposes ``close``.
        """
        response = None
        try:
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )
            for chunk in response:
                message = chunk.get("message", {}) if isinstance(chunk, dict) else getattr(chunk, "message", {})
                content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
                if content:
                    yield content
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()

    def chat_with_tools(
        self,
        messages: list,
        tools: list
    ):
        """
        Send a conversation and available tools to Ollama.

        Returns the assistant message, which may contain
        tool calls or a normal text response.
        """

        response = self.client.chat(
            model=self.model,
            messages=messages,
            tools=tools
        )

        return response.message

    def close(self):
        client = getattr(self, "client", None)
        self.client = None
        close = getattr(client, "close", None)
        if callable(close):
            close()
