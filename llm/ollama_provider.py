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
        pass