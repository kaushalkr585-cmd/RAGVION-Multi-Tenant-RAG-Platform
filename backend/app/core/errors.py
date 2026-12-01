"""Custom Domain Exceptions for the Production RAG Pipeline.

Provides typed, domain-specific exception classes that decouple internal failure
reasons from HTTP transport layers.
"""

from typing import Any, Optional


class AppException(Exception):
    """Base exception for all application-level errors."""

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidFileTypeError(AppException):
    """Raised when an uploaded file extension or MIME type is not supported."""
    pass


class FileSizeLimitError(AppException):
    """Raised when an uploaded file exceeds the configured byte threshold."""
    pass


class DocumentParsingError(AppException):
    """Raised when text or structural extraction fails from a document."""
    pass


class EmbeddingError(AppException):
    """Raised when text-to-vector embedding fails."""
    pass


class VectorStoreError(AppException):
    """Raised when vector storage, indexing, or search operations fail."""
    pass


class LLMInferenceError(AppException):
    """Raised when LLM API communication or response generation fails."""
    pass
