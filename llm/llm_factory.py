import os
from pathlib import Path

from dotenv import load_dotenv

from llm.ollama_provider import OllamaProvider


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


def create_llm_provider(provider_env="ANALYSIS_LLM_PROVIDER"):

    provider_name = os.getenv(
        provider_env,
        "ollama"
    ).strip().lower()

    if provider_env == "ANALYSIS_LLM_PROVIDER":
        prefix = "ANALYSIS"

    elif provider_env == "MCP_LLM_PROVIDER":
        prefix = "MCP"

    else:
        raise ValueError(
            f"Unsupported provider configuration: {provider_env}"
        )

    if provider_name == "ollama":

        model = os.getenv(
            f"{prefix}_OLLAMA_MODEL",
            "qwen2.5vl:7b"
        )

        host = os.getenv(
            f"{prefix}_OLLAMA_HOST"
        ) or None

        return OllamaProvider(
            model=model,
            host=host
        )

    if provider_name == "company":

        if provider_env != "MCP_LLM_PROVIDER":
            raise ValueError(
                "Company LLM is only available for MCP."
            )

        raise NotImplementedError(
            "Company LLM provider has not been implemented yet."
        )

    raise ValueError(
        f"Unsupported LLM provider: {provider_name}"
    )