"""A-03 golden-dataset loader.

Loads the desensitized dual-advisor audit cases under ``evals/cases/``
(built by ``scripts/build_a03_dataset.py``) into typed objects for the
replay/evaluation cards (A-04+).  Every case stays DRAFT: gold labels are
human-annotation drafts and never an approval.

Also provides a generic sensitive-residue scan (real emails, mainland
mobile numbers, credential-token shapes) used by the test-suite to assert
the dataset carries no leftover secrets.  Placeholders produced by the
redaction pass (``*@example.com``, ``[手机号占位]`` ...) do not match.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from cross_audit.schema import DisagreementCategory

__all__ = [
    "EvalCase",
    "EvalCaseError",
    "EvalOpinion",
    "GoldLabel",
    "ResidueHit",
    "default_cases_root",
    "label_category_coverage",
    "load_case",
    "load_cases",
    "scan_sensitive_residue",
]


class EvalCaseError(Exception):
    """Raised when a case directory is missing or malformed."""


class GoldLabel(BaseModel):
    """One human-annotated gold label for a case (always DRAFT)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    issue_id: str
    category: DisagreementCategory
    summary: str
    gpt_position: str | None = None
    gemini_position: str | None = None
    note: str | None = None


class EvalOpinion(BaseModel):
    """One advisor opinion file of a case, with its content loaded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    advisor: str
    file: str
    round: int = 1
    text: str
    content_sha256: str


class EvalCase(BaseModel):
    """A fully loaded golden case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    title: str
    date: str
    status: Literal["DRAFT"]
    directory: Path
    background_file: str
    background_derived: bool
    background_text: str
    opinions: tuple[EvalOpinion, ...] = ()
    convergence_files: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    source_files: tuple[str, ...] = ()
    labels: tuple[GoldLabel, ...] = ()


class ResidueHit(BaseModel):
    """One sensitive-residue match found by :func:`scan_sensitive_residue`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    line_no: int
    pattern: str


def default_cases_root() -> Path:
    """Default dataset location: ``<repo>/evals/cases``."""
    return Path(__file__).resolve().parent.parent / "evals" / "cases"


def _read_text(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EvalCaseError(f"cannot read {path}: {exc}") from exc


def _read_json(path: Path) -> dict:
    raw = _read_text(path)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EvalCaseError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalCaseError(f"expected a JSON object in {path}")
    return data


def load_case(case_dir: Path) -> EvalCase:
    """Load and validate one case directory."""
    case_dir = Path(case_dir)
    manifest_path = case_dir / "case.json"
    if not manifest_path.is_file():
        raise EvalCaseError(f"missing case.json in {case_dir}")
    manifest = _read_json(manifest_path)

    try:
        case_id = manifest["case_id"]
        title = manifest["title"]
        date = manifest["date"]
        status = manifest["status"]
        background_file = manifest["background_file"]
        background_derived = bool(manifest["background_derived"])
        opinion_specs = manifest["opinions"]
        convergence_files = tuple(manifest.get("convergence_files", []))
        gaps = tuple(manifest.get("gaps", []))
        source_files = tuple(manifest.get("source_files", []))
        labels_file = manifest["labels_file"]
    except KeyError as exc:
        raise EvalCaseError(f"{manifest_path}: missing key {exc}") from exc

    if status != "DRAFT":
        raise EvalCaseError(
            f"{case_id}: dataset cases must stay DRAFT, got {status!r}"
        )

    background_path = case_dir / background_file
    if not background_path.is_file():
        raise EvalCaseError(f"{case_id}: missing background {background_file}")
    background_text = _read_text(background_path)

    opinions: list[EvalOpinion] = []
    for spec in opinion_specs:
        path = case_dir / spec["file"]
        if not path.is_file():
            raise EvalCaseError(f"{case_id}: missing opinion {spec['file']}")
        raw = path.read_bytes()
        opinions.append(
            EvalOpinion(
                advisor=spec["advisor"],
                file=spec["file"],
                round=int(spec.get("round", 1)),
                text=raw.decode("utf-8"),
                content_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )

    labels_path = case_dir / labels_file
    if not labels_path.is_file():
        raise EvalCaseError(f"{case_id}: missing labels {labels_file}")
    labels_doc = _read_json(labels_path)
    if labels_doc.get("status") != "DRAFT":
        raise EvalCaseError(f"{case_id}: labels must stay DRAFT")
    try:
        labels = tuple(
            GoldLabel.model_validate(item)
            for item in labels_doc.get("labels", [])
        )
    except Exception as exc:  # pydantic ValidationError -> uniform error
        raise EvalCaseError(f"{case_id}: invalid labels: {exc}") from exc
    if not labels:
        raise EvalCaseError(f"{case_id}: no gold labels")

    return EvalCase(
        case_id=case_id,
        title=title,
        date=date,
        status=status,
        directory=case_dir,
        background_file=background_file,
        background_derived=background_derived,
        background_text=background_text,
        opinions=tuple(opinions),
        convergence_files=convergence_files,
        gaps=gaps,
        source_files=source_files,
        labels=labels,
    )


def load_cases(root: Path | None = None) -> list[EvalCase]:
    """Load every case under ``root`` (default: the repo dataset)."""
    root = Path(root) if root is not None else default_cases_root()
    if not root.is_dir():
        raise EvalCaseError(f"cases root not found: {root}")
    case_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "case.json").is_file()
    )
    if not case_dirs:
        raise EvalCaseError(f"no cases under {root}")
    return [load_case(d) for d in case_dirs]


def label_category_coverage(
    cases: list[EvalCase],
) -> set[DisagreementCategory]:
    """All gold-label categories present across the given cases."""
    return {label.category for case in cases for label in case.labels}


# ---------------------------------------------------------------------------
# Sensitive-residue scan (generic patterns only; placeholders never match)
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"sk-[A-Za-z0-9_-]{16,}")),
    ("github_token", re.compile(r"ghp_[A-Za-z0-9]{16,}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("totp_uri", re.compile(r"otpauth://")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


def scan_sensitive_residue(root: Path | None = None) -> list[ResidueHit]:
    """Scan dataset text files for leftover real-world secrets.

    Matches real email addresses (``@example.com`` placeholders excluded),
    mainland mobile numbers, and credential-token shapes.  Returns hits in
    deterministic (file, line) order.
    """
    root = Path(root) if root is not None else default_cases_root()
    hits: list[ResidueHit] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".md", ".json", ".txt"}:
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = str(path.relative_to(root))
        for line_no, line in enumerate(text.splitlines(), start=1):
            for m in _EMAIL_RE.finditer(line):
                if not m.group(0).endswith("@example.com"):
                    hits.append(
                        ResidueHit(file=rel, line_no=line_no, pattern="email")
                    )
            if _PHONE_RE.search(line):
                hits.append(
                    ResidueHit(file=rel, line_no=line_no, pattern="phone")
                )
            for name, pat in _TOKEN_PATTERNS:
                if pat.search(line):
                    hits.append(
                        ResidueHit(file=rel, line_no=line_no, pattern=name)
                    )
    return hits
