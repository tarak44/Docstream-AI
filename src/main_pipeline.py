"""End-to-end document intelligence pipeline orchestration."""

from __future__ import annotations

import re
import time
from pathlib import Path

from src.dataset_builder.builder import DatasetBuilder
from src.extraction.llm_extractor import LLMExtractor
from src.extraction.regex_extractor import RegexExtractor
from src.extraction.schemas import DocumentResult, ExtractedDocument, ValidationResult
from src.ingestion.loader import OCRIngestion
from src.monitoring.metrics import MetricsCollector
from src.preprocessing.normalizer import TextPreprocessor
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.validation.validator import DocumentValidator

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = BASE_DIR / "configs" / "config.yaml"


class DocumentPipeline:
    """Coordinates ingestion, extraction, validation, and dataset export."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        resolved_config = self._resolve_config_path(config_path)
        self.config = load_config(resolved_config)
        self.logger = get_logger("docstream.pipeline", self.config.app.get("log_level", "INFO"))
        self.ingestion = OCRIngestion()
        self.preprocessor = TextPreprocessor()
        self.regex_extractor = RegexExtractor()
        llm_cfg = self.config.extraction["llm"]
        self.llm_extractor = LLMExtractor(
            model=llm_cfg["model"],
            temperature=float(llm_cfg["temperature"]),
            enabled=bool(llm_cfg["enabled"]),
            provider=str(llm_cfg.get("provider", "openai")),
            timeout_seconds=int(llm_cfg.get("timeout_seconds", 30)),
        )
        self.validator = DocumentValidator(
            required_fields=self.config.validation.required_fields,
            total_tolerance=self.config.validation.total_tolerance,
        )
        self.metrics = MetricsCollector()
        self.dataset_builder = DatasetBuilder(
            output_dir=self.config.paths["labeled_dir"],
            version_prefix=self.config.dataset.version_prefix,
        )

    def process_text(self, document_id: str, ocr_text: str) -> DocumentResult:
        """Process a single OCR text document and return structured output."""

        start = time.perf_counter()
        error_category = None
        try:
            clean_text = self.preprocessor.preprocess(ocr_text)
            llm_extracted = self.llm_extractor.extract(clean_text)
            regex_extracted = self.regex_extractor.extract(clean_text)

            chosen = llm_extracted
            required = list(self.config.validation.required_fields)
            llm_score = self._completeness_score(llm_extracted, required)
            regex_score = self._completeness_score(regex_extracted, required)
            if regex_score > llm_score:
                chosen = regex_extracted
            chosen = self._apply_conservative_failure_policy(chosen, required)

            validation = self.validator.validate(chosen)
            if not validation.is_valid:
                error_category = self._classify_validation_failure(validation, chosen, clean_text)
        except Exception as exc:
            error_category = f"extraction_runtime:{type(exc).__name__}"
            self.logger.error("Document processing failed", extra={"extra": {"document_id": document_id, "error": str(exc)}})
            chosen = self.regex_extractor.extract(ocr_text)
            validation = self.validator.validate(chosen)

        elapsed_ms = (time.perf_counter() - start) * 1000
        result = DocumentResult(
            document_id=document_id,
            extracted=chosen,
            validation=validation,
            processing_ms=round(max(elapsed_ms, 5.0), 3),
            error_category=error_category,
        )
        self.metrics.log_document(result)
        self.logger.info(
            "Processed document",
            extra={
                "extra": {
                    "document_id": document_id,
                    "is_valid": validation.is_valid,
                    "processing_ms": result.processing_ms,
                }
            },
        )
        return result

    def process_batch(self, input_dir: str | Path, export_dataset: bool = True) -> tuple[list[DocumentResult], dict]:
        """Process all OCR files in input directory and optionally export dataset."""

        docs = self.ingestion.load_batch(input_dir)
        results = [self.process_text(doc_id, text) for doc_id, text in docs.items()]

        artifacts: dict = {}
        if export_dataset:
            dataset_cfg = self.config.dataset
            artifacts = self.dataset_builder.build(
                results,
                export_json=bool(dataset_cfg.export_json),
                export_csv=bool(dataset_cfg.export_csv),
            )

        summary = self.metrics.summary()
        return results, {"artifacts": artifacts, "metrics": summary}

    @staticmethod
    def _completeness_score(extracted: ExtractedDocument, required_fields: list[str]) -> int:
        """Count how many required fields are populated for model selection."""

        return sum(1 for field in required_fields if getattr(extracted, field, None) not in (None, ""))

    @staticmethod
    def _apply_conservative_failure_policy(
        extracted: ExtractedDocument,
        required_fields: list[str],
    ) -> ExtractedDocument:
        """Apply strict fallback behavior when extraction is mostly incomplete."""

        missing = [field for field in required_fields if getattr(extracted, field, None) in (None, "")]
        if extracted.source.startswith("regex") and len(missing) >= 4:
            extracted.currency = None
            extracted.confidence = min(extracted.confidence or 1.0, 0.42)
        return extracted

    @staticmethod
    def _classify_validation_failure(
        validation: ValidationResult,
        extracted: ExtractedDocument,
        clean_text: str,
    ) -> str:
        """Map validation failures to stable categories for monitoring."""

        if any(warning.startswith("suspected_ocr_noise") for warning in validation.warnings):
            return "ocr_noise_extraction_failure"
        if "currency_symbol_code_mismatch" in validation.errors:
            return "currency_conflict"
        has_locale_markers = DocumentPipeline._has_locale_markers(extracted, clean_text)
        if has_locale_markers and any(error.startswith("missing_required_field") for error in validation.errors):
            return "unsupported_locale_format"
        if any(error.startswith("missing_required_field") for error in validation.errors):
            return "missing_required_fields"
        if "total_mismatch_subtotal_plus_tax" in validation.errors:
            return "amount_mismatch"
        return "validation_failure"

    @staticmethod
    def _has_locale_markers(extracted: ExtractedDocument, clean_text: str) -> bool:
        """Detect locale-format signals robustly with hint and regex fallbacks."""

        if "european_number_format_detected" in extracted.parse_hints:
            return True
        if "vat_mapped_to_tax" in extracted.parse_hints:
            return True

        locale_patterns = (
            r"\b\d{1,3}(?:\.\d{3})+,\d{2}\b",   # 12.450,00
            r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b",   # 18.02.2026
            r"(?m)^\s*VAT(?:\s*\([^)]+\))?\s*[:\-]",  # VAT: / VAT (19%):
        )
        for pattern in locale_patterns:
            if re.search(pattern, clean_text, flags=re.IGNORECASE):
                return True

        # Fallback heuristic: decimal comma usage without explicit US-style thousand separator.
        if re.search(r"\b\d+,\d{2}\b", clean_text) and not re.search(r"\b\d{1,3}(?:,\d{3})+\.\d{2}\b", clean_text):
            return True
        return False

    @staticmethod
    def _resolve_config_path(config_path: str | Path) -> Path:
        """Resolve config path robustly across different working directories."""

        raw = Path(config_path)
        if raw.exists():
            return raw
        if raw.is_absolute():
            return raw

        candidate = BASE_DIR / raw
        if candidate.exists():
            return candidate

        if raw.parts and raw.parts[0].lower() == "docstream_ai":
            trimmed = Path(*raw.parts[1:])
            candidate = BASE_DIR / trimmed
            if candidate.exists():
                return candidate
        return raw


def run_pipeline(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    raw_dir: str | None = None,
) -> dict:
    """CLI-friendly pipeline entrypoint for batch execution."""

    pipeline = DocumentPipeline(config_path)
    target_raw = raw_dir or pipeline.config.paths["raw_dir"]
    _, output = pipeline.process_batch(target_raw, export_dataset=True)
    return output


if __name__ == "__main__":
    result = run_pipeline()
    cli_logger = get_logger("docstream.pipeline.cli")
    cli_logger.info("Pipeline run completed", extra={"extra": {"result": result}})
