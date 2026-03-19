import functools

from openai import AzureOpenAI
from openai.types.chat import (
    ChatCompletionDeveloperMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from src.config import get_llm_settings


class LLMConfigError(RuntimeError):
    """Raised when LLM configuration is missing or invalid."""


@functools.lru_cache()
def get_llm_client() -> AzureOpenAI:
    """Return a cached AzureOpenAI client configured from settings."""
    settings = get_llm_settings()

    return AzureOpenAI(
        api_version=settings.llm_azure_api_version,
        azure_endpoint=settings.llm_azure_endpoint,
        api_key=settings.llm_azure_api_key,
    )


def llm_call(
    messages: list[
        ChatCompletionSystemMessageParam
        | ChatCompletionUserMessageParam
        | ChatCompletionDeveloperMessageParam
    ],
) -> str:
    """Run a default chat completion using the configured Azure OpenAI deployment."""
    settings = get_llm_settings()
    client = get_llm_client()

    response = client.chat.completions.create(
        messages=messages,
        model=settings.llm_azure_deployment,
        max_tokens=settings.llm_max_completion_tokens,
        temperature=settings.llm_temperature,
        top_p=settings.llm_top_p,
        frequency_penalty=settings.llm_frequency_penalty,
        presence_penalty=settings.llm_presence_penalty,
    )

    return response.choices[0].message.content or ""