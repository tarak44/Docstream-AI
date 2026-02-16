"""LLM-backed extraction with deterministic fallback behavior."""

from __future__ import annotations

import json
import os
from typing import Any

from pydantic import ValidationError

from src.extraction.regex_extractor import RegexExtractor
from src.extraction.schemas import ExtractedDocument


class LLMExtractor:
    """Extracts structured fields using an LLM with regex fallback."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        enabled: bool = True,
        provider: str = "openai",
        timeout_seconds: int = 30,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.enabled = enabled
        self.provider = provider.lower().strip()
        self.timeout_seconds = timeout_seconds
        self.fallback = RegexExtractor()

    def extract(self, text: str) -> ExtractedDocument:
        """Run LLM extraction if available, otherwise fallback to regex extraction."""

        if not self.enabled:
            output = self.fallback.extract(text)
            output.source = "regex_fallback"
            return output

        api_key = self._get_api_key()
        if not api_key:
            output = self.fallback.extract(text)
            output.source = "regex_fallback"
            return output

        try:
            raw = self._llm_call(text, api_key)
            parsed = json.loads(raw)
            document = ExtractedDocument(**parsed, source="llm")
            return document
        except (json.JSONDecodeError, ValidationError, RuntimeError):
            output = self.fallback.extract(text)
            output.source = "regex_fallback"
            return output

    def _get_api_key(self) -> str | None:
        """Resolve API key from environment for selected provider."""

        if self.provider == "groq":
            return os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        if self.provider == "openai":
            return os.getenv("OPENAI_API_KEY")
        return None

    def _llm_call(self, text: str, api_key: str) -> str:
        """Call provider SDK and return raw JSON response content."""

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is required for LLM extraction") from exc

        base_url = None
        if self.provider == "groq":
            base_url = "https://api.groq.com/openai/v1"
        elif self.provider != "openai":
            raise RuntimeError(f"Unsupported llm provider: {self.provider}")

        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        response = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            timeout=self.timeout_seconds,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a deterministic invoice extraction engine. "
                        "Extract structured invoice data from OCR text with high precision. "
                        "OCR may contain character substitutions (e.g., O/0, 1/l/I, 5/S, Z/2), "
                        "spacing noise, and capitalization noise. "
                        "Never hallucinate or guess. If a field cannot be confidently identified, return null. "
                        "Extract only these keys: vendor_name, invoice_number, date, subtotal, tax, total, currency, line_items, confidence. "
                        "Required fields are: vendor_name, invoice_number, date, subtotal, total, currency. "
                        "Normalize only when confident: dates to YYYY-MM-DD when possible, amounts to float, and currency symbols to ISO codes "
                        "(\u20B9->INR, $->USD, \u20AC->EUR). "
                        "Return only a valid JSON object with exactly those keys. "
                        "Use null for unknown scalar fields and [] for missing line_items. "
                        "confidence must be a number from 0 to 1."
                    ),
                },
                {"role": "user", "content": text},
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("Empty response content from LLM")
        return content
