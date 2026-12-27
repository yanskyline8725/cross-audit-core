"""Deterministic context bundler for Cross-Audit.

Reads local background files, validates them as strict UTF-8, computes a
SHA-256 snapshot of the raw bytes and renders a deterministic
``prompt_bundle.md`` with line-number injection.  The same inputs always
produce byte-identical bundle output (no timestamps, no absolute paths,
no randomness).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .schema import SourceRefV2


class BundlerError(Exception):
    """Raised when a source file cannot be read or is not valid UTF-8."""


def split_lines(text: str) -> list[str]:
    """Split text into lines on '\\n' only (no newline normalisation).

    A trailing newline terminates the last line instead of starting a new
    empty one.  An empty text counts as one empty line, so a whole-file
    SourceRef always has ``line_end >= line_start == 1``.
    """

    if text == "":
        return [""]
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return lines


@dataclass(frozen=True)
class SourceFile:
    """One background file read by the bundler."""

    relative_path: str
    text: str
    lines: list[str]
    content_sha256: str
    source_ref: SourceRefV2


def read_source_file(path: str | Path, vault_id: str = "local-files") -> SourceFile:
    """Read one file as strict UTF-8 and build its whole-file SourceRef."""

    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise BundlerError(f"cannot read source file: {p} ({exc})") from exc
    try:
        text = raw.decode("utf-8")  # strict: never errors="replace"
    except UnicodeDecodeError as exc:
        raise BundlerError(f"source file is not valid UTF-8: {p} ({exc})") from exc

    lines = split_lines(text)
    digest = hashlib.sha256(raw).hexdigest()
    source_ref = SourceRefV2(
        vault_id=vault_id,
        relative_path=p.as_posix(),
        heading_path=[],
        line_start=1,
        # Empty file -> lines == [""] -> line_end == 1 (see split_lines).
        line_end=len(lines),
        content_sha256=digest,
        source_hash=digest,
        trust="untrusted_external",
    )
    return SourceFile(
        relative_path=p.as_posix(),
        text=text,
        lines=lines,
        content_sha256=digest,
        source_ref=source_ref,
    )


def build_prompt_bundle(question: str, sources: list[SourceFile]) -> str:
    """Render the deterministic prompt bundle for *question* and *sources*."""

    parts: list[str] = [
        "# Prompt Bundle",
        "",
        "## Question",
        "",
        question,
        "",
        "## Sources",
        "",
    ]
    for idx, src in enumerate(sources, start=1):
        parts.append(f"### Source {idx}: {src.relative_path}")
        parts.append(f"- content_sha256: {src.content_sha256}")
        parts.append(f"- line_count: {len(src.lines)}")
        parts.append("")
        parts.append("```text")
        for lineno, line in enumerate(src.lines, start=1):
            parts.append(f"{lineno} | {line}")
        parts.append("```")
        parts.append("")
    return "\n".join(parts).rstrip("\n") + "\n"


def bundle_files(
    paths: list[str | Path],
    question: str,
    vault_id: str = "local-files",
) -> tuple[str, list[SourceFile]]:
    """Read all *paths* and return ``(bundle_text, sources)``.

    Any unreadable or non-UTF-8 file aborts the whole bundle with
    :class:`BundlerError`; no partial bundle is produced.
    """

    sources = [read_source_file(p, vault_id=vault_id) for p in paths]
    return build_prompt_bundle(question, sources), sources
