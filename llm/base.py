from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass

    def chat_with_tools(self, messages: list, tools: list):
        """
        Send messages and available tools to the LLM.

        The LLM can either return a normal response
        or request execution of one or more tools.
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} does not support tool calling."
        )

    @abstractmethod
    def close(self):
        pass