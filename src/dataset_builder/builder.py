"""Builds labeled datasets and exports versioned artifacts."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from src.extraction.schemas import DocumentResult


class DatasetBuilder:
    """Persists validated document outputs into versioned dataset files."""

    def __init__(self, output_dir: str | Path, version_prefix: str = "v") -> None:
        self.output_dir = Path(output_dir)
        self.version_prefix = version_prefix
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        results: list[DocumentResult],
        *,
        export_json: bool = True,
        export_csv: bool = True,
    ) -> dict[str, Path]:
        """Write configured labeled dataset artifacts and return output paths."""

        if not export_json and not export_csv:
            return {}

        version = self._next_version()
        json_path = self.output_dir / f"{version}_labeled.json"
        csv_path = self.output_dir / f"{version}_labeled.csv"

        serialized = [self._serialize_result(res) for res in results]
        artifacts: dict[str, Path] = {}
        if export_json:
            with json_path.open("w", encoding="utf-8") as f:
                json.dump(serialized, f, ensure_ascii=False, indent=2)
            artifacts["json"] = json_path

        if export_csv:
            self._export_csv(csv_path, serialized)
            artifacts["csv"] = csv_path
        return artifacts

    def _next_version(self) -> str:
        """Generate deterministic version ID based on timestamp ordering."""

        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        return f"{self.version_prefix}{stamp}"

    @staticmethod
    def _serialize_result(result: DocumentResult) -> dict:
        """Flatten result into dataset record with metadata."""

        payload = result.model_dump()
        payload["created_at"] = result.created_at.isoformat()
        return payload

    @staticmethod
    def _export_csv(csv_path: Path, records: list[dict]) -> None:
        """Export record list into flattened CSV format."""

        fieldnames = [
            "document_id",
            "vendor_name",
            "invoice_number",
            "date",
            "subtotal",
            "tax",
            "total",
            "currency",
            "source",
            "processing_ms",
            "is_valid",
            "errors",
            "warnings",
            "error_category",
            "created_at",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in records:
                extracted = row["extracted"]
                validation = row["validation"]
                writer.writerow(
                    {
                        "document_id": row["document_id"],
                        "vendor_name": extracted.get("vendor_name"),
                        "invoice_number": extracted.get("invoice_number"),
                        "date": extracted.get("date"),
                        "subtotal": extracted.get("subtotal"),
                        "tax": extracted.get("tax"),
                        "total": extracted.get("total"),
                        "currency": extracted.get("currency"),
                        "source": extracted.get("source"),
                        "processing_ms": row.get("processing_ms"),
                        "is_valid": validation.get("is_valid"),
                        "errors": "|".join(validation.get("errors", [])),
                        "warnings": "|".join(validation.get("warnings", [])),
                        "error_category": row.get("error_category"),
                        "created_at": row.get("created_at"),
                    }
                )
