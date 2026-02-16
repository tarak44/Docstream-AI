"""Unit tests for dataset building/export behavior."""

import csv
import json
from datetime import UTC, datetime

from src.dataset_builder.builder import DatasetBuilder
from src.extraction.schemas import DocumentResult, ExtractedDocument, ValidationResult


def _sample_result(doc_id: str = "doc-1") -> DocumentResult:
    return DocumentResult(
        document_id=doc_id,
        extracted=ExtractedDocument(
            vendor_name="Store",
            invoice_number="INV-1",
            date="2025-01-10",
            subtotal=10.0,
            tax=1.0,
            total=11.0,
            currency="USD",
            source="regex",
        ),
        validation=ValidationResult(is_valid=True, errors=[], warnings=[], normalized_fields={}, confidence_score=0.95),
        processing_ms=12.5,
        error_category=None,
        created_at=datetime.now(UTC),
    )


def test_dataset_builder_writes_json_and_csv(tmp_path) -> None:
    builder = DatasetBuilder(output_dir=tmp_path, version_prefix="v")
    artifacts = builder.build([_sample_result()])

    assert artifacts["json"].exists()
    assert artifacts["csv"].exists()

    data = json.loads(artifacts["json"].read_text(encoding="utf-8"))
    assert data[0]["document_id"] == "doc-1"

    with artifacts["csv"].open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["invoice_number"] == "INV-1"


def test_dataset_builder_versions_are_prefixed(tmp_path) -> None:
    builder = DatasetBuilder(output_dir=tmp_path, version_prefix="release-")
    artifacts = builder.build([_sample_result("doc-2")])
    assert artifacts["json"].name.startswith("release-")


def test_dataset_builder_respects_export_flags(tmp_path) -> None:
    builder = DatasetBuilder(output_dir=tmp_path, version_prefix="v")

    csv_only = builder.build([_sample_result("doc-3")], export_json=False, export_csv=True)
    assert "json" not in csv_only
    assert "csv" in csv_only
    assert csv_only["csv"].exists()

    json_only = builder.build([_sample_result("doc-4")], export_json=True, export_csv=False)
    assert "csv" not in json_only
    assert "json" in json_only
    assert json_only["json"].exists()

    none = builder.build([_sample_result("doc-5")], export_json=False, export_csv=False)
    assert none == {}
