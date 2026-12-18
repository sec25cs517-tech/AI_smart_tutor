"""Shared configuration for cloud LLMs used by CrewAI agents."""

import os
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from crewai import LLM
from dotenv import dotenv_values, load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOTENV_PATH = PROJECT_ROOT / ".env"


def _read_llm_settings() -> dict[str, str]:
    """Load project settings while preserving non-empty deployment variables."""
    load_dotenv(DOTENV_PATH, override=False)
    file_settings = dotenv_values(DOTENV_PATH)
    settings = {}
    for name in ("LLM_MODEL", "LLM_API_KEY", "GROQ_API_KEY", "LLM_BASE_URL"):
        environment_value = os.getenv(name, "").strip()
        file_value = (file_settings.get(name) or "").strip()
        settings[name] = environment_value or file_value
    return settings


class CloudLLMConfigurationError(RuntimeError):
    """Raised when the cloud model settings are missing or unsafe to use."""


def format_llm_error(error: Exception) -> str:
    """Return useful provider diagnostics while redacting configured secrets."""
    settings = _read_llm_settings()
    error_name = type(error).__name__
    status_code = getattr(error, "status_code", None)
    error_code = getattr(error, "code", None)
    if not isinstance(error_code, str):
        error_code = None

    body = getattr(error, "body", None)
    if error_code is None and isinstance(body, dict):
        body_error = body.get("error")
        if isinstance(body_error, dict) and isinstance(body_error.get("code"), str):
            error_code = body_error["code"]

    raw_detail = str(error).replace("\r", " ").replace("\n", " ")
    api_key = settings["LLM_API_KEY"] or settings["GROQ_API_KEY"]
    if api_key:
        raw_detail = raw_detail.replace(api_key, "[REDACTED]")
    raw_detail = re.sub(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*",
        "Bearer [REDACTED]",
        raw_detail,
    )
    raw_detail = re.sub(
        r"(?i)\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{8,}",
        "[REDACTED_API_KEY]",
        raw_detail,
    )
    raw_detail = re.sub(
        r"(?i)(api[_ -]?key\s*[:=]\s*)['\"]?[^,\s'\"}]+",
        r"\1[REDACTED]",
        raw_detail,
    )
    raw_detail = raw_detail[:500]

    searchable_detail = f"{error_name} {error_code or ''} {raw_detail}".casefold(
    )
    if status_code in (401, 403) or "authentication" in error_name.casefold():
        category = "Authentication/authorization failure"
        guidance = "Verify the key is active and allowed to use this model."
    elif (
        "insufficient_quota" in searchable_detail
        or "quota" in searchable_detail
        or "billing" in searchable_detail
        or "payment" in searchable_detail
    ):
        category = "Quota or billing failure"
        guidance = "Check API billing, available credits, and project limits."
    elif status_code == 429 or "ratelimit" in error_name.casefold():
        category = "Rate limit"
        guidance = "Check provider limits and retry after the cooldown."
    elif (
        status_code == 400
        or "invalid model" in searchable_detail
        or "model_not_found" in searchable_detail
    ):
        category = "Invalid model or request configuration"
        guidance = "Verify LLM_MODEL is available to this provider account."
    elif (
        "connection" in error_name.casefold()
        or "timeout" in error_name.casefold()
    ):
        category = "Network connection or timeout"
        guidance = "Check network access to the provider and retry."
    else:
        category = "Provider request failure"
        guidance = "Check the provider status and the diagnostic details."

    status_detail = (
        f"HTTP {status_code}" if isinstance(
            status_code, int) else "HTTP status unavailable"
    )
    code_detail = (
        f", provider code {error_code}"
        if error_code and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", error_code)
        else ""
    )
    detail = raw_detail or "No additional message was supplied by the SDK."
    return (
        f"{category} ({error_name}, {status_detail}{code_detail}). "
        f"{guidance} Diagnostic detail: {detail}"
    )


@lru_cache(maxsize=1)
def create_cloud_llm() -> LLM:
    """Return one shared CrewAI LLM configured from project credentials."""
    settings = _read_llm_settings()

    model = settings["LLM_MODEL"]
    api_key = settings["LLM_API_KEY"] or settings["GROQ_API_KEY"]
    base_url = settings["LLM_BASE_URL"]

    if not model or not api_key:
        raise CloudLLMConfigurationError(
            "Cloud AI is not configured. Check LLM_MODEL and GROQ_API_KEY in .env."
        )

    placeholder_values = (
        "replace_with_your_cloud_api_key",
        "replace_with_test_placeholder",
        "your_api_key",
        "your_api_key_here",
    )

    if any(value in api_key.lower() for value in placeholder_values):
        raise CloudLLMConfigurationError(
            "Cloud AI is not configured. Add a valid API key to the project-root .env file."
        )

    if model.lower().startswith(("ollama/", "ollama_chat/")):
        raise CloudLLMConfigurationError(
            "Local Ollama models are not supported."
        )

    if "/" not in model or any(character.isspace() for character in model):
        raise CloudLLMConfigurationError(
            "LLM_MODEL must use provider/model format."
        )

    provider, model_name = model.split("/", 1)

    if base_url:
        parsed_url = urlparse(base_url)
        if parsed_url.scheme.lower() != "https" or not parsed_url.hostname:
            raise CloudLLMConfigurationError(
                "LLM_BASE_URL must be a valid HTTPS URL."
            )

    try:
        if provider.lower() == "groq":
            # Keep the complete Groq model identifier.
            llm_settings = {
                "model": model,
                "api_key": api_key,
                "temperature": 0.3,

            }
        else:
            llm_settings = {
                "model": model_name,
                "api_key": api_key,
                "provider": provider,
                "temperature": 0.3,

            }

        if base_url:
            llm_settings["base_url"] = base_url

        return LLM(**llm_settings)

    except ValueError as error:
        raise CloudLLMConfigurationError(
            "CrewAI could not configure this provider/model."
        ) from error
