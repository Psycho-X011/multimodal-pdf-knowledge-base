import os
from pathlib import Path

from dotenv import load_dotenv

from llm.ollama_provider import OllamaProvider


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


def choose_installed_model(installed_models, *, requires_vision=False):
    """Choose only from an explicit local inventory; never invent/download a tag."""
    names = []
    for item in installed_models:
        if isinstance(item, dict):
            name = item.get("model") or item.get("name")
            vision = item.get("vision", False)
        else:
            name, vision = str(item), False
        if name and (not requires_vision or vision):
            names.append(name)
    return sorted(set(names))[0] if names else None


def default_model_for_role(installed_models, role="analysis"):
    """Return a measured local default, or None when no honest default exists."""
    return choose_installed_model(installed_models, requires_vision=role == "analysis")


def create_llm_provider(provider_env="ANALYSIS_LLM_PROVIDER", *, provider_name=None):

    provider_name = os.getenv(
        provider_env,
        "ollama"
    ).strip().lower() if provider_name is None else str(provider_name).strip().lower()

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

        from llm.company_provider import CompanyProvider

        return CompanyProvider(
            base_url=os.getenv("COMPANY_LLM_BASE_URL", ""),
            model=os.getenv("COMPANY_LLM_MODEL", ""),
            timeout=os.getenv("COMPANY_LLM_TIMEOUT", "60"),
        )

    raise ValueError(
        f"Unsupported LLM provider: {provider_name}"
    )
