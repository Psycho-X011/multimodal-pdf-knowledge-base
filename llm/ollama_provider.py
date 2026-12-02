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

        return response["message"]["content"]

    def close(self):
        pass