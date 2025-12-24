"""Ollama LLM implementation."""

from typing import AsyncIterator, Optional

from ollama import AsyncClient

from .base import BaseLLM, LLMResponse, Message


class OllamaLLM(BaseLLM):
    """LLM implementation using Ollama Python library."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama2",
        timeout: float = 120.0,
    ) -> None:
        """
        Initialize Ollama LLM client.

        Args:
            base_url: Ollama API base URL
            model: Model name to use
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = AsyncClient(host=base_url, timeout=timeout)

    async def close(self) -> None:
        """Close the client (no-op for ollama client)."""
        pass

    async def __aenter__(self) -> "OllamaLLM":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()

    def _format_messages(self, messages: list[Message]) -> list[dict[str, str]]:
        """Format messages for Ollama API."""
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
        options = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        response = await self._client.chat(
            model=self.model,
            messages=self._format_messages(messages),
            stream=False,
            options=options,
        )

        return LLMResponse(
            content=response["message"]["content"],
            model=response["model"],
            total_tokens=response.get("eval_count", 0)
            + response.get("prompt_eval_count", 0),
            prompt_tokens=response.get("prompt_eval_count"),
            completion_tokens=response.get("eval_count"),
        )

    async def generate_stream(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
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
        options = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        stream = await self._client.chat(
            model=self.model,
            messages=self._format_messages(messages),
            stream=True,
            options=options,
        )

        async for chunk in stream:
            if "message" in chunk and "content" in chunk["message"]:
                content = chunk["message"]["content"]
                if content:
                    yield content

    async def health_check(self) -> bool:
        """
        Check if the Ollama service is available.

        Returns:
            True if service is healthy, False otherwise
        """
        try:
            await self._client.list()
            return True
        except Exception:
            return False
