from openai import OpenAI

from llm.base import BaseLLMProvider


class CompanyProvider(BaseLLMProvider):

    def __init__(
        self,
        base_url,
        api_key,
        model
    ):

        self.model = model

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key
        )

    def generate(self, prompt: str):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.choices[0].message.content or ""

    def chat_with_tools(self, messages: list, tools: list):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools
        )

        return response.choices[0].message

    def close(self):
        self.client.close()