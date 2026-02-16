"""Rule-based validation for extracted invoice and receipt fields."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any

from dateutil import parser as date_parser

from src.extraction.schemas import ExtractedDocument, ValidationResult
from src.validation.confidence import compute_confidence_scores


class DocumentValidator:
    """Applies strict validation and normalization rules to extracted fields."""

    def __init__(self, required_fields: list[str], total_tolerance: float = 0.05) -> None:
        self.required_fields = required_fields
        self.total_tolerance = total_tolerance
        self.extraction_weight = 0.4
        self.validation_weight = 0.6

    def validate(self, extracted: ExtractedDocument) -> ValidationResult:
        """Validate and normalize extracted content with confidence scoring."""

        errors: list[str] = []
        warnings: list[str] = []
        normalized: dict[str, Any] = extracted.model_dump(by_alias=True)

        for field in self.required_fields:
            value = getattr(extracted, field, None)
            if value in (None, ""):
                errors.append(f"missing_required_field:{field}")

        if extracted.date:
            normalized_date, date_error = self._normalize_date(extracted.date)
            if date_error:
                errors.append(date_error)
            else:
                normalized["date"] = normalized_date
                if normalized_date != extracted.date:
                    warnings.append("date_normalized_to_iso")

        if extracted.currency:
            normalized["currency"] = extracted.currency.upper()
        if "currency_symbol_code_mismatch" in extracted.parse_hints:
            errors.append("currency_symbol_code_mismatch")
            conflict_meta = {
                "declared_currency": extracted.parse_metadata.get("declared_currency"),
                "inferred_currency": extracted.parse_metadata.get("inferred_currency"),
            }
            normalized.setdefault("_validation_meta", {}).update(conflict_meta)
        self._add_payment_state_metadata_and_warnings(extracted, normalized, warnings)

        if self._has_negative_amounts(extracted):
            warnings.append("negative_amounts_detected")
            if extracted.total is not None and extracted.total < 0:
                warnings.append("credit_note_inferred")
                normalized["document_type"] = "credit_note"

        if extracted.total is not None and extracted.subtotal is not None:
            tax = extracted.tax or 0.0
            expected = extracted.subtotal + tax
            difference = round(extracted.total - expected, 2)
            abs_difference = abs(difference)
            if abs_difference > self.total_tolerance:
                errors.append("total_mismatch_subtotal_plus_tax")
                normalized.setdefault("_validation_meta", {}).update({
                    "calculated_total": round(expected, 2),
                    "declared_total": round(extracted.total, 2),
                    "difference": difference,
                    "tolerance_threshold": self.total_tolerance,
                    "tolerance_applied": False,
                })
            elif abs_difference > 0:
                warnings.append("minor_rounding_difference_detected")
                normalized.setdefault("_validation_meta", {}).update({
                    "calculated_total": round(expected, 2),
                    "declared_total": round(extracted.total, 2),
                    "difference": difference,
                    "tolerance_threshold": self.total_tolerance,
                    "tolerance_applied": True,
                })

        item_error = self._validate_line_items(extracted)
        if item_error:
            warnings.append(item_error)
        if extracted.source.startswith("regex"):
            warnings.append("extraction_source_rule_based")
        warnings.extend(hint for hint in extracted.parse_hints if hint != "currency_symbol_code_mismatch")
        warnings.extend(self._ocr_noise_warnings(extracted))

        confidence, extraction_score, validation_score = self._compute_confidence(extracted, errors, warnings)
        extracted.confidence = extraction_score
        normalized["confidence"] = extraction_score
        normalized["_confidence_meta"] = {
            "extraction_score": extraction_score,
            "validation_score": validation_score,
            "final_score": confidence,
            "weights": {
                "extraction": self.extraction_weight,
                "validation": self.validation_weight,
            },
        }
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            normalized_fields=normalized,
            confidence_score=confidence,
        )

    @staticmethod
    def _normalize_date(raw_date: str) -> tuple[str | None, str | None]:
        """Normalize date to ISO format and return potential errors."""

        try:
            stripped = raw_date.strip()
            # Prefer D/M/Y interpretation for slash/dot-separated invoice dates.
            if re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}$", stripped) or re.match(r"^\d{1,2}\.\d{1,2}\.\d{2,4}$", stripped):
                parsed = date_parser.parse(stripped, dayfirst=True, yearfirst=False, fuzzy=False)
            else:
                parsed = date_parser.parse(stripped, dayfirst=False, fuzzy=True)
            return parsed.date().isoformat(), None
        except (ValueError, OverflowError):
            return None, "invalid_date_format"

    @staticmethod
    def _validate_line_items(extracted: ExtractedDocument) -> str | None:
        """Check whether line item totals match quantity x unit_price."""

        for item in extracted.line_items:
            expected = round(item.quantity * item.unit_price, 2)
            if abs(item.total - expected) > 0.01:
                return "line_item_total_inconsistency"
        return None

    @staticmethod
    def _ocr_noise_warnings(extracted: ExtractedDocument) -> list[str]:
        """Detect likely OCR corruption patterns in extracted text fields."""

        warnings: list[str] = []
        if extracted.vendor_name and re.search(r"[A-Za-z]+\d+[A-Za-z]+", extracted.vendor_name):
            warnings.append("suspected_ocr_noise_vendor_name")
        if extracted.invoice_number and re.search(r"\d+[A-Za-z]+\d+", extracted.invoice_number):
            warnings.append("suspected_ocr_noise_invoice_number")
        if warnings:
            warnings.append("suspected_ocr_noise")
        return warnings

    @staticmethod
    def _has_negative_amounts(extracted: ExtractedDocument) -> bool:
        """Return true when any monetary field is negative."""

        for value in (extracted.subtotal, extracted.tax, extracted.total):
            if value is not None and value < 0:
                return True
        return False

    def _add_payment_state_metadata_and_warnings(
        self,
        extracted: ExtractedDocument,
        normalized: dict[str, Any],
        warnings: list[str],
    ) -> None:
        """Attach payment-state metadata and consistency warnings."""

        amount_paid = extracted.parse_metadata.get("amount_paid")
        amount_due = extracted.parse_metadata.get("amount_due")
        payment_state = extracted.parse_metadata.get("payment_state")

        meta_updates: dict[str, Any] = {}
        if isinstance(amount_paid, (int, float)):
            meta_updates["amount_paid"] = round(float(amount_paid), 2)
        if isinstance(amount_due, (int, float)):
            meta_updates["amount_due"] = round(float(amount_due), 2)
        if isinstance(payment_state, str):
            meta_updates["payment_state"] = payment_state
        if meta_updates:
            normalized.setdefault("_validation_meta", {}).update(meta_updates)

        if (
            extracted.total is not None
            and isinstance(amount_paid, (int, float))
            and isinstance(amount_due, (int, float))
        ):
            expected_due = round(extracted.total - float(amount_paid), 2)
            declared_due = round(float(amount_due), 2)
            if abs(expected_due - declared_due) > self.total_tolerance:
                warnings.append("payment_balance_mismatch")
                normalized.setdefault("_validation_meta", {}).update(
                    {
                        "calculated_amount_due": expected_due,
                        "declared_amount_due": declared_due,
                    }
                )

    def _compute_confidence(
        self,
        extracted: ExtractedDocument,
        errors: list[str],
        warnings: list[str],
    ) -> tuple[float, float, float]:
        """Compute confidence using canonical deterministic scoring helper."""

        required_total = len(self.required_fields)
        required_extracted = sum(
            1 for field in self.required_fields if getattr(extracted, field, None) not in (None, "")
        )

        noise_penalty = 0.0
        if "suspected_ocr_noise" in warnings:
            noise_penalty += 0.15
        if any(warning.startswith("suspected_ocr_noise_") for warning in warnings):
            noise_penalty += 0.05
        if "negative_amounts_detected" in warnings:
            noise_penalty += 0.05
        noise_penalty = min(1.0, noise_penalty)

        conflict_penalty = 0.0
        if "currency_symbol_code_mismatch" in errors or "currency_conflict_detected" in warnings:
            conflict_penalty += 0.3
        if "multiple_identifier_candidates_detected" in warnings:
            conflict_penalty += 0.05
        if "multiple_total_candidates_detected" in warnings:
            conflict_penalty += 0.05
        if "multiple_amount_currencies_detected" in warnings:
            conflict_penalty += 0.05
        conflict_penalty = min(1.0, conflict_penalty)

        missing_required = any(error.startswith("missing_required_field") for error in errors)
        arithmetic_valid = (
            not missing_required
            and "total_mismatch_subtotal_plus_tax" not in errors
            and "payment_balance_mismatch" not in warnings
        )
        locale_valid = "invalid_date_format" not in errors
        tolerance_penalty = 0.12 if "minor_rounding_difference_detected" in warnings else 0.0
        currency_conflict_penalty = (
            0.35
            if "currency_symbol_code_mismatch" in errors
            else (0.15 if "currency_conflict_detected" in warnings else 0.0)
        )
        payment_penalty = 0.0
        if "partial_payment_detected" in warnings:
            payment_penalty += 0.05
        if "credit_note_inferred" in warnings:
            payment_penalty += 0.1
        if "payment_balance_mismatch" in warnings:
            payment_penalty += 0.15
        payment_penalty = min(1.0, payment_penalty)

        scores = compute_confidence_scores(
            required_fields_total=required_total,
            required_fields_extracted=required_extracted,
            noise_penalty=noise_penalty,
            conflict_penalty=conflict_penalty,
            arithmetic_valid=arithmetic_valid,
            locale_valid=locale_valid,
            tolerance_penalty=tolerance_penalty,
            currency_conflict_penalty=currency_conflict_penalty,
            payment_penalty=payment_penalty,
        )

        extraction_score = round(scores["extraction_score"], 2)
        validation_score = round(scores["validation_score"], 2)
        final_score = round(scores["final_confidence"], 2)
        return final_score, extraction_score, validation_score
