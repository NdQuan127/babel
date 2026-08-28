"""User-facing exceptions for document ingestion and preprocessing."""


class IngestError(RuntimeError):
    """Base exception for input processing errors."""


class MinerUError(IngestError):
    """Exception for MinerU request, parsing, or output processing failures."""


class MinerUTimeoutError(MinerUError):
    """Exception when MinerU task does not complete within timeout."""
