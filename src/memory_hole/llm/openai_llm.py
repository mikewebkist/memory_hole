"""OpenAI LLM implementation."""

from typing import AsyncIterator, Optional

from openai import AsyncOpenAI

from .base import BaseLLM, LLMResponse, Message


class OpenAILLM(BaseLLM):
    """LLM implementation using OpenAI API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4",
        base_url: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        """
        Initialize OpenAI LLM client.

        Args:
            api_key: OpenAI API key
            model: Model name to use (e.g., "gpt-4", "gpt-3.5-turbo")
            base_url: Optional custom API base URL (for OpenAI-compatible APIs)
            timeout: Request timeout in seconds
        """
        self.model = model
        self.timeout = timeout
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    async def close(self) -> None:
        """Close the client."""
        await self._client.close()

    async def __aenter__(self) -> "OpenAILLM":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()

    def _format_messages(self, messages: list[Message]) -> list[dict[str, str]]:
        """Format messages for OpenAI API."""
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    async def generate(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """
        Generate a completion for the given messages.

        Args:
            messages: List of conversation messages
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse containing the generated text and metadata
        """
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=self._format_messages(messages),
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        usage = response.usage
        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=response.model,
            total_tokens=usage.total_tokens if usage else None,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )

    async def generate_stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = 1000,
    ) -> AsyncIterator[str]:
        """
        Generate a completion with streaming output.

        Args:
            messages: List of conversation messages
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate

        Yields:
            String chunks as they are generated
        """
        stream = await self._client.chat.completions.create(
            model=self.model,
            messages=self._format_messages(messages),
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def health_check(self) -> bool:
        """
        Check if the OpenAI service is available.

        Returns:
            True if service is healthy, False otherwise
        """
        try:
            # Make a minimal request to check API availability
            await self._client.models.list()
            return True
        except Exception:
            return False
