"""Adapters that turn external answers into standard ModelOpinion objects."""

from .cli_adapter import (
    AgyAdapter,
    CliAdapterError,
    CliFailureKind,
    OpenCodeAdapter,
)
from .manual import ManualFileAdapter, OpinionImportError

__all__ = [
    "AgyAdapter",
    "CliAdapterError",
    "CliFailureKind",
    "ManualFileAdapter",
    "OpenCodeAdapter",
    "OpinionImportError",
]
