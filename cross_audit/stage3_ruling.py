"""Stage 3 (card A-07): the human ruling gate.

Stage 2 ends with a draft in ``NEEDS_VERIFICATION`` (for outstanding
fact-check items, verification issues, or topic conflicts) or
``READY_FOR_REVIEW``. Stage 3 is the human's gate on top of that draft —
deterministic bookkeeping only, no model calls:

- **Verification resolution**: while the draft is
  ``NEEDS_VERIFICATION`` because of the Stage 2 Fact-Check Queue, a
  human records a resolution note for *every* queued item; only then
  may the draft advance to ``READY_FOR_REVIEW``.  The machine can
  queue items, it cannot clear them.
  Topic conflicts share the Fact-Check Queue's verification resolution
  workflow and each requires a human resolution before the gate clears.
- **Evidence send-back**: from ``READY_FOR_REVIEW`` a human may
  request more evidence instead of ruling; the draft returns to
  ``NEEDS_VERIFICATION`` (the A-07 schema edge) and stays un-rulable
  until every pending evidence request is supplied, which moves it
  back to ``READY_FOR_REVIEW``.
- **Ruling**: approve / reject, only from ``READY_FOR_REVIEW`` with
  no pending evidence requests or unresolved topic conflicts. The ruling
  goes through :meth:`DecisionDraft.transition_to`, so a non-empty
  ``human_approver`` is mandatory and the terminal states stay
  terminal.

Traceability: every gate action appends one JSON object to
``<run_dir>/stage3_log.jsonl`` (append-only, sequence-numbered) and
the derived gate state (verification resolutions, evidence requests)
is kept in ``<run_dir>/stage3_gate.json``. The run directory is locked
through each action. A durable journal allows the next Stage 3 access
to finish publication if a write is interrupted.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Concatenate, ParamSpec, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from .bundler import BundlerError, read_source_file
from .schema import (
    AuditStatus, DecisionDraft, DisagreementCategory, SourceRefV2, without_v1_issue_scope,
)
from .stage2_compare import ComparisonResult, Stage2Error, topic_conflict_key

GATE_FILE = "stage3_gate.json"
LOG_FILE = "stage3_log.jsonl"
COMPARISON_FILE = "stage2_comparison.json"
DRAFT_FILE = "decision_draft.json"
_PENDING_FILE = ".stage3-pending.json"
_TEMP_FILE = ".stage3-write.tmp"


class Stage3Error(Exception):
    """Stage 3 validation or storage failure."""


class RulingDecision(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class EvidenceRequest(BaseModel):
    """One outstanding request for more evidence."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    requested_by: str = Field(min_length=1)
    supplied: bool = False
    supplied_by: str | None = None
    supply_note: str | None = None


class GateState(BaseModel):
    """Derived Stage 3 state persisted in ``stage3_gate.json``."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    verification_resolutions: dict[str, str] = Field(default_factory=dict)
    conflict_resolutions: dict[str, str] = Field(default_factory=dict)
    evidence_requests: list[EvidenceRequest] = Field(default_factory=list)

    def pending_evidence(self) -> list[EvidenceRequest]:
        return [r for r in self.evidence_requests if not r.supplied]


class GateEvent(BaseModel):
    """One append-only entry of ``stage3_log.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    seq: int = Field(ge=1)
    at: datetime
    actor: str = Field(min_length=1)
    action: str = Field(min_length=1)
    note: str = ""
    items: list[str] = Field(default_factory=list)
    draft_status_after: AuditStatus


# ---------------------------------------------------------------------------
# Run-directory plumbing
# ---------------------------------------------------------------------------


@contextmanager
def _stage3_session(run_dir: Path) -> Iterator[None]:
    """Lock the run directory across recovery, validation and publication."""

    if not run_dir.is_dir():
        raise Stage3Error(f"not a run directory (no {DRAFT_FILE}): {run_dir}")
    try:
        fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            # The directory inode stays stable when the data files are replaced.
            fcntl.flock(fd, fcntl.LOCK_EX)
            _recover_commit(run_dir)
            yield
        finally:
            os.close(fd)
    except OSError as exc:
        raise Stage3Error(f"stage 3 run I/O failed for {run_dir}: {exc}") from exc


_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


def _serialized(
    action: Callable[Concatenate[Path, _Params], _Result],
) -> Callable[Concatenate[str | Path, _Params], _Result]:
    @wraps(action)
    def run(run_dir: str | Path, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        path = Path(run_dir)
        with _stage3_session(path):
            return action(path, *args, **kwargs)

    return run


def _sync_directory(run_dir: Path) -> None:
    fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replace_file(path: Path, content: str) -> None:
    temp = path.with_name(_TEMP_FILE)
    with temp.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    temp.replace(path)


def _recover_commit(run_dir: Path) -> None:
    pending = run_dir / _PENDING_FILE
    if not pending.is_file():
        return
    # Keep the after-images until every replacement is durable. Replaying
    # the full log image preserves its prefix and cannot duplicate an event.
    updates = json.loads(pending.read_text(encoding="utf-8"))
    # A previous process may have stopped immediately after renaming the journal.
    _sync_directory(run_dir)
    for name in (COMPARISON_FILE, GATE_FILE, DRAFT_FILE):
        if name in updates:
            _replace_file(run_dir / name, updates[name])
    _sync_directory(run_dir)
    _replace_file(run_dir / LOG_FILE, updates[LOG_FILE])
    _sync_directory(run_dir)
    pending.unlink()
    _sync_directory(run_dir)


def _load_draft(run_dir: Path, *, legacy_export: bool = False) -> DecisionDraft:
    path = run_dir / DRAFT_FILE
    if not path.is_file():
        raise Stage3Error(f"not a run directory (no {DRAFT_FILE}): {run_dir}")
    raw = path.read_text(encoding="utf-8")
    if legacy_export:
        return DecisionDraft.model_validate(without_v1_issue_scope(json.loads(raw)))
    return DecisionDraft.model_validate_json(raw)


def _load_comparison(run_dir: Path, *, legacy_export: bool = False) -> ComparisonResult:
    path = run_dir / COMPARISON_FILE
    if not path.is_file():
        raise Stage3Error(
            f"stage 3 requires a stage 2 comparison ({COMPARISON_FILE})"
        )
    raw = path.read_text(encoding="utf-8")
    if legacy_export:
        body = json.loads(raw)
        if isinstance(body, dict) and body.get("pcl_premises") is None:
            return ComparisonResult.model_validate(without_v1_issue_scope(body))
    return ComparisonResult.model_validate_json(raw)


def _load_gate(run_dir: Path, run_id: str) -> GateState:
    path = run_dir / GATE_FILE
    if path.is_file():
        gate = GateState.model_validate_json(
            path.read_text(encoding="utf-8")
        )
        if gate.run_id != run_id:
            raise Stage3Error(
                f"gate state belongs to run {gate.run_id!r}, not {run_id!r}"
            )
        return gate
    return GateState(run_id=run_id)


def _commit(
    run_dir: Path,
    *,
    draft: DecisionDraft,
    gate: GateState | None = None,
    comparison: ComparisonResult | None = None,
    actor: str,
    action: str,
    note: str,
    items: list[str],
) -> GateEvent:
    path = run_dir / LOG_FILE
    log = path.read_bytes().decode("utf-8") if path.is_file() else ""
    event = GateEvent(
        seq=sum(1 for line in log.splitlines() if line.strip()) + 1,
        at=datetime.now(timezone.utc),
        actor=actor,
        action=action,
        note=note,
        items=items,
        draft_status_after=draft.status,
    )
    if log and not log.endswith("\n"):
        log += "\n"
    updates = {
        DRAFT_FILE: draft.model_dump_json(indent=2) + "\n",
        LOG_FILE: log + event.model_dump_json() + "\n",
    }
    if gate is not None:
        updates[GATE_FILE] = gate.model_dump_json(indent=2) + "\n"
    if comparison is not None:
        updates[COMPARISON_FILE] = comparison.model_dump_json(indent=2) + "\n"
    _replace_file(run_dir / _PENDING_FILE, json.dumps(updates, ensure_ascii=False))
    _recover_commit(run_dir)
    return event


def read_log(run_dir: str | Path) -> list[GateEvent]:
    """Read the full Stage 3 audit trail of a run (oldest first)."""

    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return []
    with _stage3_session(run_dir):
        return _read_log(run_dir)


def _read_log(run_dir: Path) -> list[GateEvent]:
    path = run_dir / LOG_FILE
    if not path.is_file():
        return []
    return [
        GateEvent.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _require_actor(actor: str) -> None:
    if not actor or not actor.strip():
        raise Stage3Error("a non-empty human actor is required")


def _open_topic_conflicts(gate: GateState, comparison: ComparisonResult) -> list[str]:
    keys = map(topic_conflict_key, comparison.topic_conflicts)
    return [key for key in keys if key not in gate.conflict_resolutions]


def _maybe_advance_to_ready(
    draft: DecisionDraft, gate: GateState, comparison: ComparisonResult
) -> None:
    """Move NEEDS_VERIFICATION -> READY_FOR_REVIEW when unblocked."""

    if draft.status != AuditStatus.NEEDS_VERIFICATION:
        return
    if gate.pending_evidence():
        return
    if comparison.missing_evidence_claim_ids or any(
        item.item_id not in gate.verification_resolutions for item in comparison.fact_check_queue
    ):
        return
    if _open_topic_conflicts(gate, comparison):
        return
    if comparison.pcl_premises is not None:
        try:
            comparison.require_evidence()
        except Stage2Error:
            return
    draft.transition_to(AuditStatus.READY_FOR_REVIEW)


# ---------------------------------------------------------------------------
# Gate actions
# ---------------------------------------------------------------------------


@_serialized
def resolve_verification(
    run_dir: Path,
    *,
    actor: str,
    resolutions: dict[str, str],
) -> GateEvent:
    """Record human resolutions for the Fact-Check Queue and topic conflicts.

    Every queued item and topic conflict requires a non-empty resolution
    note. The draft advances to ``READY_FOR_REVIEW`` when all gate
    requirements are met.
    """

    _require_actor(actor)
    draft = _load_draft(run_dir)
    if draft.status != AuditStatus.NEEDS_VERIFICATION:
        raise Stage3Error(
            "verification can only be resolved from "
            f"NEEDS_VERIFICATION, got {draft.status.value}"
        )
    comparison = _load_comparison(run_dir)
    queued = [item.item_id for item in comparison.fact_check_queue]
    conflicts = [topic_conflict_key(conflict) for conflict in comparison.topic_conflicts]
    missing_queue = [key for key in queued if not resolutions.get(key, "").strip()]
    missing_conflicts = [key for key in conflicts if not resolutions.get(key, "").strip()]
    missing_notes = []
    if missing_queue:
        missing_notes.append(f"missing resolution notes for fact-check items: {missing_queue}")
    if missing_conflicts:
        missing_notes.append(
            f"missing resolution notes for topic conflicts: {missing_conflicts}"
        )
    if missing_notes:
        raise Stage3Error("; ".join(missing_notes))
    items = [*queued, *conflicts]
    known = set(items)
    unknown = [key for key in resolutions if key not in known]
    if unknown:
        raise Stage3Error(f"resolutions name unknown items: {unknown}")
    gate = _load_gate(run_dir, draft.run_id)
    gate.verification_resolutions.update(
        {key: resolutions[key].strip() for key in queued}
    )
    gate.conflict_resolutions.update(
        {key: resolutions[key].strip() for key in conflicts}
    )
    _maybe_advance_to_ready(draft, gate, comparison)
    return _commit(
        run_dir,
        draft=draft,
        gate=gate,
        actor=actor,
        action="verification_resolved",
        note="; ".join(
            f"{key}: {resolutions[key].strip()}" for key in items
        ),
        items=items,
    )


@_serialized
def bind_evidence(
    run_dir: Path,
    *,
    actor: str,
    bindings: list[tuple[str, str]],
) -> GateEvent:
    """Bind real files to missing claims and recheck the same draft."""

    _require_actor(actor)
    draft = _load_draft(run_dir)
    if draft.status != AuditStatus.NEEDS_VERIFICATION:
        raise Stage3Error("sources can only be bound from NEEDS_VERIFICATION")
    comparison = _load_comparison(run_dir)
    if comparison.pcl_premises is None:
        raise Stage3Error("source binding requires a v2 comparison")
    if (comparison.question, comparison.issues) != (draft.question, draft.issues):
        raise Stage3Error("draft and comparison disagree")
    gate = _load_gate(run_dir, draft.run_id)
    claims = {claim.claim_id: claim for claim in comparison.claims}
    to_bind: dict[str, list[SourceRefV2]] = {}
    if not bindings:
        raise Stage3Error("provide at least one source binding as CLAIM_ID=PATH")
    for claim_id, path in bindings:
        if claim_id not in claims or claims[claim_id].evidence:
            raise Stage3Error(f"claim does not have a missing source: {claim_id!r}")
        if not path:
            raise Stage3Error(f"source path is empty for claim {claim_id!r}")
        try:
            source = read_source_file(Path(path).resolve())
        except BundlerError as exc:
            raise Stage3Error(str(exc)) from exc
        if not source.text.strip():
            raise Stage3Error(f"source file is empty: {path}")
        refs = to_bind.setdefault(claim_id, [])
        if source.source_ref not in refs:
            refs.append(source.source_ref)

    for claim_id, refs in to_bind.items():
        claims[claim_id].evidence = refs
    for issue in comparison.issues:
        evidence = []
        for claim_id in issue.claim_ids:
            for ref in claims[claim_id].evidence:
                if ref not in evidence:
                    evidence.append(ref)
        issue.evidence = evidence
    comparison.missing_evidence_claim_ids = [
        claim.claim_id for claim in comparison.claims if not claim.evidence
    ]
    comparison.early_stop = False
    comparison.early_stop_reason = "sources bound after comparison, human review required"

    # A verification issue can require human resolution even with an empty queue.
    has_open_issue = (
        not comparison.fact_check_queue
        and any(i.category == DisagreementCategory.NEEDS_VERIFICATION for i in comparison.issues)
        and not any(event.action == "verification_resolved" for event in _read_log(run_dir))
    )
    draft.issues = comparison.issues
    if not has_open_issue:
        _maybe_advance_to_ready(draft, gate, comparison)
    return _commit(
        run_dir,
        draft=draft,
        comparison=comparison,
        actor=actor,
        action="sources_bound",
        note=comparison.approval_evidence_ref(),
        items=list(to_bind),
    )


@_serialized
def request_evidence(
    run_dir: Path,
    *,
    actor: str,
    detail: str,
) -> GateEvent:
    """Send a review-ready draft back for more evidence."""

    _require_actor(actor)
    if not detail or not detail.strip():
        raise Stage3Error("an evidence request needs a non-empty detail")
    draft = _load_draft(run_dir)
    if draft.status != AuditStatus.READY_FOR_REVIEW:
        raise Stage3Error(
            "evidence can only be requested from READY_FOR_REVIEW, "
            f"got {draft.status.value}"
        )
    gate = _load_gate(run_dir, draft.run_id)
    request_id = f"ev-{len(gate.evidence_requests) + 1}"
    gate.evidence_requests.append(
        EvidenceRequest(
            request_id=request_id,
            detail=detail.strip(),
            requested_by=actor,
        )
    )
    draft.transition_to(AuditStatus.NEEDS_VERIFICATION)
    return _commit(
        run_dir,
        draft=draft,
        gate=gate,
        actor=actor,
        action="evidence_requested",
        note=detail.strip(),
        items=[request_id],
    )


@_serialized
def supply_evidence(
    run_dir: Path,
    *,
    actor: str,
    request_id: str,
    note: str,
) -> GateEvent:
    """Supply one outstanding evidence request.

    When the last pending request is supplied and the other gate
    requirements are met, the draft returns to ``READY_FOR_REVIEW``.
    """

    _require_actor(actor)
    if not note or not note.strip():
        raise Stage3Error("supplying evidence needs a non-empty note")
    draft = _load_draft(run_dir)
    if draft.status != AuditStatus.NEEDS_VERIFICATION:
        raise Stage3Error(
            "evidence can only be supplied from NEEDS_VERIFICATION, "
            f"got {draft.status.value}"
        )
    gate = _load_gate(run_dir, draft.run_id)
    target = next(
        (r for r in gate.evidence_requests if r.request_id == request_id),
        None,
    )
    if target is None:
        raise Stage3Error(f"unknown evidence request: {request_id!r}")
    if target.supplied:
        raise Stage3Error(
            f"evidence request {request_id!r} is already supplied"
        )
    target.supplied = True
    target.supplied_by = actor
    target.supply_note = note.strip()
    if not gate.pending_evidence():
        _maybe_advance_to_ready(draft, gate, _load_comparison(run_dir))
    return _commit(
        run_dir,
        draft=draft,
        gate=gate,
        actor=actor,
        action="evidence_supplied",
        note=note.strip(),
        items=[request_id],
    )


@_serialized
def rule(
    run_dir: Path,
    *,
    actor: str,
    decision: RulingDecision,
    note: str = "",
) -> GateEvent:
    """Record the human ruling: approve or reject the draft.

    Requires ``READY_FOR_REVIEW``, completed evidence requests and
    resolved topic conflicts.
    """

    _require_actor(actor)
    draft = _load_draft(run_dir)
    if draft.status != AuditStatus.READY_FOR_REVIEW:
        if decision == RulingDecision.APPROVE and (run_dir / COMPARISON_FILE).is_file():
            missing = _load_comparison(run_dir).missing_evidence_claim_ids
            if missing:
                raise Stage3Error(f"missing SourceRef evidence (claims: {missing})")
        raise Stage3Error(
            f"ruling requires READY_FOR_REVIEW, got {draft.status.value}"
        )
    gate = _load_gate(run_dir, draft.run_id)
    pending = gate.pending_evidence()
    if pending:
        raise Stage3Error(
            "cannot rule while evidence requests are pending: "
            f"{[r.request_id for r in pending]}"
        )
    approved_evidence = []
    if (run_dir / COMPARISON_FILE).is_file():
        comparison = _load_comparison(run_dir)
        open_conflicts = _open_topic_conflicts(gate, comparison)
        if open_conflicts:
            raise Stage3Error(
                f"cannot rule while topic conflicts are unresolved: {open_conflicts}"
            )
        if decision == RulingDecision.APPROVE and comparison.pcl_premises is not None:
            if (comparison.question, comparison.issues) != (draft.question, draft.issues):
                raise Stage3Error("draft and comparison disagree")
            try:
                comparison.require_evidence()
            except Stage2Error as exc:
                raise Stage3Error(str(exc)) from exc
            approved_evidence = [comparison.approval_evidence_ref()]

    target = (
        AuditStatus.APPROVED
        if decision == RulingDecision.APPROVE
        else AuditStatus.REJECTED
    )
    draft.transition_to(target, human_approver=actor)
    return _commit(
        run_dir,
        draft=draft,
        # Direct rulings also persist an empty gate for the exporter.
        gate=gate if not (run_dir / GATE_FILE).is_file() else None,
        actor=actor,
        action="approved" if target == AuditStatus.APPROVED else "rejected",
        note=note,
        items=approved_evidence,
    )


@_serialized
def gate_status(run_dir: Path) -> dict:
    """Summary of a run's Stage 3 position (for CLI display)."""

    draft = _load_draft(run_dir)
    gate = _load_gate(run_dir, draft.run_id)
    queue_open: list[str] = []
    conflicts_open: list[str] = []
    if (run_dir / COMPARISON_FILE).is_file():
        comparison = _load_comparison(run_dir)
        queue_open = [
            item.item_id
            for item in comparison.fact_check_queue
            if item.item_id not in gate.verification_resolutions
        ]
        conflicts_open = _open_topic_conflicts(gate, comparison)
    return {
        "run_id": draft.run_id,
        "draft_status": draft.status.value,
        "human_approver": draft.human_approver,
        "fact_check_open": queue_open,
        "topic_conflicts_open": conflicts_open,
        "evidence_pending": [
            r.request_id for r in gate.pending_evidence()
        ],
        "events": len(_read_log(run_dir)),
    }
