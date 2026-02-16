"""Deterministic regex-based extraction of invoice/receipt fields."""

from __future__ import annotations

import re
from typing import Pattern

from src.extraction.schemas import ExtractedDocument, LineItem


class RegexExtractor:
    """Extracts key fields using compiled regex patterns."""

    def __init__(self) -> None:
        amount_pattern = (
            r"(?P<value>(?:\(\s*)?(?:[-+]\s*)?(?:(?:USD|EUR|GBP|INR|JPY|CAD|AUD)|[^\w\s])?\s*"
            r"(?:[-+]\s*)?(?:[0-9]{1,3}(?:[.,][0-9]{3})+(?:[.,][0-9]{1,2})?|[0-9]+(?:[.,][0-9]{1,2})?)(?:\s*\))?)"
        )
        self.line_item_pattern = re.compile(
            r"^\s*\d+\.\s*(?P<description>.+?)\s*\|\s*Qty:\s*(?P<quantity>[0-9]+(?:[.,][0-9]+)?)\s*\|\s*"
            r"Rate:\s*(?P<unit_price>[-+0-9.,()]+)\s*\|\s*Amount:\s*(?P<amount>[-+0-9.,()]+)\s*$",
            re.IGNORECASE,
        )
        self.patterns: dict[str, Pattern[str]] = {
            "vendor_name": re.compile(r"^\s*(?:vendor|merchant|store|seller|from)\s*[:\-]\s*(?P<value>[^\n]+)$", re.IGNORECASE | re.MULTILINE),
            "invoice_number": re.compile(r"^\s*(?:invoice(?:\s*(?:no|number|#))?|receipt\s*#)\s*[:\-]?\s*(?P<value>[A-Z0-9\-\/]+)$", re.IGNORECASE | re.MULTILINE),
            "date": re.compile(r"^\s*(?:(?:invoice\s*)?date)\s*[:\-]?\s*(?P<value>\d{4}-\d{2}-\d{2}|\d{2}[./-]\d{2}[./-]\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})$", re.IGNORECASE | re.MULTILINE),
            "subtotal": re.compile(rf"^\s*(?:subtotal|sub total)\s*[:\-]?\s*{amount_pattern}$", re.IGNORECASE | re.MULTILINE),
            "tax": re.compile(rf"^\s*(?:tax|vat|gst(?:\s*\([^)]+\))?)\s*[:\-]?\s*{amount_pattern}$", re.IGNORECASE | re.MULTILINE),
            "total": re.compile(rf"^\s*(?:total\s*due|grand\s*total|total(?:\s*amount)?)\s*[:\-]?\s*{amount_pattern}$", re.IGNORECASE | re.MULTILINE),
            "currency": re.compile(r"\b(?P<value>USD|EUR|GBP|INR|JPY|CAD|AUD)\b|(?P<inr_symbol>₹)", re.IGNORECASE),
        }
        self.identifier_patterns: tuple[Pattern[str], ...] = (
            re.compile(r"^\s*(?:invoice(?:\s*(?:no|number|#))?)\s*[:\-]?\s*(?P<value>[A-Z0-9\-\/]+)\s*$", re.IGNORECASE),
            re.compile(r"^\s*(?:reference(?:\s*(?:no|number|#))?|ref(?:\s*(?:no|#))?)\s*[:\-]?\s*(?P<value>[A-Z0-9\-\/]+)\s*$", re.IGNORECASE),
            re.compile(r"^\s*(?:order\s*(?:id|no|number|#))\s*[:\-]?\s*(?P<value>[A-Z0-9\-\/]+)\s*$", re.IGNORECASE),
            re.compile(r"^\s*(?:(?:po|p\.o\.)\s*(?:number|no|#)?|purchase\s*order(?:\s*(?:number|no|#))?)\s*[:\-]?\s*(?P<value>[A-Z0-9\-\/]+)\s*$", re.IGNORECASE),
        )
        self.total_candidate_pattern = re.compile(
            r"^\s*(?P<label>grand\s*total|total\s*due|total\s*amount|total|amount\s*paid|amount\s*due|balance\s*due|amount\s*payable)\s*[:\-]\s*(?P<value>.+)$",
            re.IGNORECASE,
        )
        self.amount_paid_pattern = re.compile(
            r"^\s*(?:amount\s*paid|paid\s*amount)\s*[:\-]\s*(?P<value>.+)$",
            re.IGNORECASE,
        )
        self.amount_due_pattern = re.compile(
            r"^\s*(?:amount\s*due|balance\s*due|outstanding(?:\s*amount)?)\s*[:\-]\s*(?P<value>.+)$",
            re.IGNORECASE,
        )

    def extract(self, text: str) -> ExtractedDocument:
        """Extract structured document fields from preprocessed text."""

        values: dict[str, object] = {key: None for key in self.patterns}
        hints: set[str] = set()
        amount_currencies: set[str] = set()
        generic_currency: str | None = None
        parse_metadata: dict[str, object] = {}
        for field, pattern in self.patterns.items():
            match = pattern.search(text)
            if not match:
                continue
            if field == "currency":
                raw_value = (match.groupdict().get("value") or "INR").strip()
            else:
                raw_value = match.group("value").strip()
            if field in {"subtotal", "tax", "total"}:
                values[field] = self._parse_amount(raw_value)
                amount_currency = self._extract_currency_token(raw_value)
                if amount_currency:
                    amount_currencies.add(amount_currency)
                if self._looks_european_number(raw_value):
                    hints.add("european_number_format_detected")
                if field == "tax" and "vat" in match.group(0).lower():
                    hints.add("vat_mapped_to_tax")
            elif field == "currency":
                generic_currency = raw_value.upper()
            else:
                values[field] = raw_value

        explicit_currency = self._extract_explicit_currency(text)
        amount_currency = None
        if len(amount_currencies) == 1:
            amount_currency = next(iter(amount_currencies))
        elif len(amount_currencies) > 1:
            hints.add("multiple_amount_currencies_detected")

        if explicit_currency and amount_currency and explicit_currency != amount_currency:
            hints.add("currency_symbol_code_mismatch")
            hints.add("currency_conflict_detected")
            values["currency"] = amount_currency
            parse_metadata.update({
                "declared_currency": explicit_currency,
                "inferred_currency": amount_currency,
            })
        elif explicit_currency:
            values["currency"] = explicit_currency
        elif amount_currency:
            values["currency"] = amount_currency
        elif generic_currency:
            values["currency"] = generic_currency
        else:
            for token in ("USD", "EUR", "GBP", "INR"):
                if token in text.upper():
                    values["currency"] = token
                    break
        if not values.get("vendor_name"):
            values["vendor_name"] = self._infer_vendor_name(text)
        if len(self._identifier_candidates(text)) > 1:
            hints.add("multiple_identifier_candidates_detected")
        if len(self._total_candidates(text)) > 1:
            hints.add("multiple_total_candidates_detected")
        payment_amounts = self._extract_payment_amounts(text)
        parse_metadata.update(payment_amounts)
        amount_due = payment_amounts.get("amount_due")
        if isinstance(amount_due, (int, float)):
            if abs(float(amount_due)) > 0.009:
                hints.add("partial_payment_detected")
                parse_metadata["payment_state"] = "partially_paid"
            else:
                parse_metadata["payment_state"] = "paid_in_full"
        values["line_items"] = self._extract_line_items(text)
        values["parse_hints"] = sorted(hints)
        if parse_metadata:
            values["parse_metadata"] = parse_metadata

        extracted = ExtractedDocument(**values, source="regex")
        extracted.confidence = self._estimate_confidence(extracted)
        if "currency_symbol_code_mismatch" in extracted.parse_hints:
            extracted.confidence = min(extracted.confidence or 1.0, 0.82)
        return extracted

    @staticmethod
    def _parse_amount(raw: str) -> float | None:
        """Parse amount tokens into float values."""

        stripped = raw.strip()
        is_negative = bool(re.search(r"-\s*\d", stripped)) or (stripped.startswith("(") and stripped.endswith(")"))
        normalized = re.sub(r"[^0-9.,]", "", raw)
        if not normalized:
            return None

        if "." in normalized and "," in normalized:
            # 10.550,00 -> 10550.00 ; 10,550.00 -> 10550.00
            if normalized.rfind(",") > normalized.rfind("."):
                normalized = normalized.replace(".", "").replace(",", ".")
            else:
                normalized = normalized.replace(",", "")
        elif "," in normalized:
            # 1900,00 -> 1900.00 ; 12,450 -> 12450
            if re.search(r",\d{1,2}$", normalized):
                normalized = normalized.replace(".", "").replace(",", ".")
            else:
                normalized = normalized.replace(",", "")
        elif normalized.count(".") > 1:
            # 10.550.000 -> 10550000
            normalized = normalized.replace(".", "")
        elif re.search(r"^\d{1,3}\.\d{3}$", normalized):
            # 10.550 -> 10550
            normalized = normalized.replace(".", "")

        try:
            parsed = float(normalized) if normalized else None
            if parsed is None:
                return None
            if is_negative:
                return -abs(parsed)
            return parsed
        except ValueError:
            return None

    @staticmethod
    def _looks_european_number(raw: str) -> bool:
        """Detect common EU number formatting (thousands dot + decimal comma)."""

        candidate = re.sub(r"[^0-9.,]", "", raw)
        if not candidate:
            return False
        return bool(
            re.search(r"^\d{1,3}(?:\.\d{3})+,\d{1,2}$", candidate)
            or re.search(r"^\d+,\d{1,2}$", candidate)
        )

    @staticmethod
    def _extract_currency_token(raw: str) -> str | None:
        """Extract one currency code/symbol from an amount token."""

        upper = raw.upper()
        for code in ("USD", "EUR", "GBP", "INR", "JPY", "CAD", "AUD"):
            if code in upper:
                return code
        if "₹" in raw:
            return "INR"
        if "€" in raw:
            return "EUR"
        if "$" in raw:
            return "USD"
        return None

    @staticmethod
    def _extract_explicit_currency(text: str) -> str | None:
        """Extract currency from dedicated currency label line if present."""

        match = re.search(
            r"^\s*currency\s*[:\-]\s*(?P<value>USD|EUR|GBP|INR|JPY|CAD|AUD)\s*$",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        return match.group("value").upper() if match else None

    def _identifier_candidates(self, text: str) -> set[str]:
        """Collect unique candidate IDs from invoice-like identifier labels."""

        candidates: set[str] = set()
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            for pattern in self.identifier_patterns:
                match = pattern.match(stripped)
                if match:
                    candidates.add(match.group("value").upper())
                    break
        return candidates

    def _total_candidates(self, text: str) -> list[str]:
        """Collect total-like monetary labels observed in the document."""

        labels: list[str] = []
        seen: set[str] = set()
        for line in text.splitlines():
            match = self.total_candidate_pattern.match(line.strip())
            if not match:
                continue
            amount = self._parse_amount(match.group("value"))
            if amount is None:
                continue
            label = re.sub(r"\s+", "_", match.group("label").strip().lower())
            if label not in seen:
                seen.add(label)
                labels.append(label)
        return labels

    def _extract_payment_amounts(self, text: str) -> dict[str, float]:
        """Extract payment-state amounts from labeled fields when present."""

        out: dict[str, float] = {}
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            paid_match = self.amount_paid_pattern.match(stripped)
            if paid_match:
                paid = self._parse_amount(paid_match.group("value"))
                if paid is not None:
                    out["amount_paid"] = round(paid, 2)
                continue
            due_match = self.amount_due_pattern.match(stripped)
            if due_match:
                due = self._parse_amount(due_match.group("value"))
                if due is not None:
                    out["amount_due"] = round(due, 2)
        return out

    @staticmethod
    def _infer_vendor_name(text: str) -> str | None:
        """Infer vendor from first meaningful line when no explicit label exists."""

        blocked_prefixes = (
            "invoice",
            "receipt",
            "date",
            "bill to",
            "items",
            "subtotal",
            "tax",
            "gst",
            "total",
            "payment due",
            "bank details",
            "gstin",
        )
        for line in text.splitlines():
            candidate = line.strip()
            if not candidate:
                continue
            lowered = candidate.lower()
            if any(lowered.startswith(prefix) for prefix in blocked_prefixes):
                continue
            return candidate
        return None

    def _extract_line_items(self, text: str) -> list[LineItem]:
        """Parse OCR item rows into structured line items."""

        items: list[LineItem] = []
        for line in text.splitlines():
            match = self.line_item_pattern.match(line)
            if not match:
                continue
            description = match.group("description").strip()
            quantity = self._parse_amount(match.group("quantity")) or 0.0
            unit_price = self._parse_amount(match.group("unit_price")) or 0.0
            total = self._parse_amount(match.group("amount")) or 0.0
            items.append(
                LineItem(
                    description=description,
                    quantity=quantity,
                    unit_price=unit_price,
                    total=total,
                )
            )
        return items

    @staticmethod
    def _estimate_confidence(extracted: ExtractedDocument) -> float:
        """Return bounded confidence for rule-based extraction."""

        required = (
            extracted.vendor_name,
            extracted.invoice_number,
            extracted.date,
            extracted.subtotal,
            extracted.total,
            extracted.currency,
        )
        present = sum(1 for value in required if value not in (None, ""))
        score = 0.45 + (present * 0.07)
        if extracted.tax is not None:
            score += 0.03
        if extracted.line_items:
            score += 0.03
        return round(min(0.9, max(0.0, score)), 4)
