"""OCR preprocessing and normalization utilities."""

from __future__ import annotations

import re
import unicodedata


class TextPreprocessor:
    """Normalizes OCR text noise into cleaner extraction-ready content."""

    _artifact_patterns = [
        re.compile(r"[\u200b\ufeff]"),
        re.compile(r"[|]{2,}"),
        re.compile(r"[_]{2,}"),
    ]
    _currency_symbol_map = {
        "$": "USD",
        "₹": "INR",
        "€": "EUR",
        "EUR": "EUR",
        "GBP": "GBP",
    }

    def preprocess(self, text: str) -> str:
        """Apply deterministic normalization steps to OCR text."""

        clean = unicodedata.normalize("NFKC", text)
        clean = self._strip_artifacts(clean)
        clean = self._normalize_whitespace(clean)
        clean = self._normalize_currency_tokens(clean)
        return clean.strip()

    def _strip_artifacts(self, text: str) -> str:
        """Remove common OCR artifact characters/patterns."""

        clean = text
        for pattern in self._artifact_patterns:
            clean = pattern.sub(" ", clean)
        return clean

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Collapse repeated whitespace while keeping line boundaries useful."""

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
        return "\n".join(line for line in lines if line)

    def _normalize_currency_tokens(self, text: str) -> str:
        """Normalize currency symbols to explicit 3-letter currency codes."""

        output = text
        for symbol, code in self._currency_symbol_map.items():
            output = output.replace(symbol, f" {code} ")
        lines = [re.sub(r"\s+", " ", line).strip() for line in output.split("\n")]
        return "\n".join(line for line in lines if line)
