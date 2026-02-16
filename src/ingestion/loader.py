"""Raw OCR text ingestion from files and directories."""

from __future__ import annotations

from pathlib import Path


class IngestionError(Exception):
    """Raised when OCR ingestion fails."""


class OCRIngestion:
    """Loads OCR text documents from single files or batch directories."""

    def __init__(self, allowed_extensions: set[str] | None = None) -> None:
        self.allowed_extensions = allowed_extensions or {".txt", ".ocr", ".text"}

    def load_file(self, file_path: str | Path) -> str:
        """Load and validate OCR text from a file."""

        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise IngestionError(f"File not found: {path}")
        if path.suffix.lower() not in self.allowed_extensions:
            raise IngestionError(f"Unsupported extension '{path.suffix}' for {path.name}")
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise IngestionError(f"Failed to read file {path}: {exc}") from exc

    def load_batch(self, directory: str | Path) -> dict[str, str]:
        """Load all supported OCR files in a directory, keyed by file stem."""

        base = Path(directory)
        if not base.exists() or not base.is_dir():
            raise IngestionError(f"Directory not found: {base}")

        batch: dict[str, str] = {}
        for file_path in sorted(base.iterdir()):
            if file_path.suffix.lower() in self.allowed_extensions and file_path.is_file():
                batch[file_path.stem] = self.load_file(file_path)
        return batch
