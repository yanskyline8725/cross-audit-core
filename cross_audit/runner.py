"""Dual-path CLI runner with concurrency and manual degradation (A-05).

Orchestrates the controlled CLI adapters over one existing run
directory (created by ``cross_audit init``):

- Paths run **concurrently** (one thread per subprocess-bound path).
- A successful path persists its opinion exactly like the manual
  channel does (``opinions/<advisor>.md`` + ``.json``) plus its raw
  evidence under ``cli_evidence/``.
- A failed path **degrades to ManualFileAdapter** when the human has
  dropped a file at ``<run_dir>/manual/<advisor_id>.md``; the opinion
  is then imported losslessly and the outcome is recorded as
  ``degraded-manual`` — never disguised as a CLI success.
- A failed path with no manual drop is recorded as ``failed`` with its
  classified reason.  **No opinion is ever fabricated** from a failed
  response, and the draft only advances ``CREATED ->
  INDEPENDENT_DONE`` when at least two opinions are registered.
- Every run writes ``cli_run_report.json`` into the run directory with
  the per-path outcomes, durations and degradation reasons.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .adapters.cli_adapter import (
    CliAdapterError,
    CliOpinionResult,
    SubprocessCliAdapter,
)
from .adapters.manual import ManualFileAdapter
from .schema import AuditStatus, DecisionDraft, ModelOpinion


@dataclass
class PathOutcome:
    advisor_id: str
    adapter: str
    status: str  # "ok" | "degraded-manual" | "failed"
    duration_s: float | None = None
    failure_kind: str | None = None
    failure_detail: str | None = None
    opinion_sha256: str | None = None
    imported_via: str | None = None


@dataclass
class RunReport:
    run_id: str
    mode: str
    outcomes: list[PathOutcome] = field(default_factory=list)
    draft_status: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _persist_opinion(
    run_dir: Path, opinion: ModelOpinion
) -> None:
    opinions_dir = run_dir / "opinions"
    opinions_dir.mkdir(exist_ok=True)
    (opinions_dir / f"{opinion.advisor_id}.md").write_bytes(
        opinion.raw_markdown.encode("utf-8")
    )
    (opinions_dir / f"{opinion.advisor_id}.json").write_text(
        opinion.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def _run_one_path(
    run_dir: Path,
    adapter: SubprocessCliAdapter,
    advisor_id: str,
    bundle_text: str,
    manual: ManualFileAdapter,
    allow_fallback: bool,
) -> PathOutcome:
    evidence_dir = run_dir / "cli_evidence"
    try:
        result: CliOpinionResult = adapter.generate_opinion(
            bundle_text, advisor_id, evidence_dir
        )
    except CliAdapterError as exc:
        drop = run_dir / "manual" / f"{advisor_id}.md"
        if allow_fallback and drop.is_file():
            opinion = manual.import_opinion(drop, advisor_id)
            _persist_opinion(run_dir, opinion)
            return PathOutcome(
                advisor_id=advisor_id,
                adapter=adapter.name,
                status="degraded-manual",
                failure_kind=exc.kind.value,
                failure_detail=exc.detail,
                opinion_sha256=opinion.content_sha256,
                imported_via="manual",
            )
        return PathOutcome(
            advisor_id=advisor_id,
            adapter=adapter.name,
            status="failed",
            failure_kind=exc.kind.value,
            failure_detail=exc.detail,
        )
    _persist_opinion(run_dir, result.opinion)
    meta_path = evidence_dir / f"{advisor_id}.meta.json"
    meta_path.write_text(
        json.dumps(asdict(result.record), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    return PathOutcome(
        advisor_id=advisor_id,
        adapter=result.record.adapter,
        status="ok",
        duration_s=result.record.duration_s,
        opinion_sha256=result.opinion.content_sha256,
        imported_via="cli",
    )


def run_cli_paths(
    run_dir: str | Path,
    paths: list[tuple[SubprocessCliAdapter, str]],
    *,
    mode: str = "auto",
    allow_fallback: bool = True,
) -> RunReport:
    """Run CLI *paths* concurrently over the run at *run_dir*.

    ``paths`` is a list of ``(adapter, advisor_id)`` pairs.  Returns the
    run report (also written to ``<run_dir>/cli_run_report.json``).
    """

    run_dir = Path(run_dir)
    draft_path = run_dir / "decision_draft.json"
    bundle_path = run_dir / "prompt_bundle.md"
    if not draft_path.is_file() or not bundle_path.is_file():
        raise ValueError(f"not a run directory: {run_dir}")
    bundle_text = bundle_path.read_text(encoding="utf-8")
    draft = DecisionDraft.model_validate_json(
        draft_path.read_text(encoding="utf-8")
    )
    manual = ManualFileAdapter()

    with ThreadPoolExecutor(max_workers=max(1, len(paths))) as pool:
        outcomes = list(
            pool.map(
                lambda pair: _run_one_path(
                    run_dir, pair[0], pair[1], bundle_text, manual,
                    allow_fallback,
                ),
                paths,
            )
        )

    for outcome in outcomes:
        if (
            outcome.status in ("ok", "degraded-manual")
            and outcome.advisor_id not in draft.opinion_advisor_ids
        ):
            draft.opinion_advisor_ids = [
                *draft.opinion_advisor_ids,
                outcome.advisor_id,
            ]
    if (
        draft.status == AuditStatus.CREATED
        and len(draft.opinion_advisor_ids) >= 2
    ):
        draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    draft_path.write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    report = RunReport(
        run_id=draft.run_id, mode=mode, outcomes=outcomes,
        draft_status=draft.status.value,
    )
    (run_dir / "cli_run_report.json").write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report
