"""Stage 3 export (card A-08): the approved decision package.

Once a run's draft is ``APPROVED`` at the Stage 3 human gate, this
module freezes the whole ruling into one self-contained JSON package
(format ``cross-audit.decision``) that PCL (the ledger project)
imports as a decision snapshot — the first link of the three-project
chain B (knowledge) -> A (deliberation) -> PCL (record).

The package carries everything PCL needs to render and cite the
decision without ever opening this repo: the question, the ruling
(approver, approval time and note, taken from the ``approved`` event
of ``stage3_log.jsonl`` — the log is the authority, not the draft
file), every issue with its category and summary, the full claim
table with SourceRef evidence chains, the human verification
resolutions, the evidence-request trail and the Stage 3 event chain
with its own digest.

Determinism and idempotency:

- ``idempotency_key`` is ``cross-audit:decision:<sha256(run_id)>`` —
  it names the run across format versions.
- ``payload_sha256`` is the SHA-256 of the canonical JSON of the
  whole package minus the ``payload_sha256`` field itself (keys
  sorted, compact separators, raw Unicode). The frozen v1 external
  form strips the historical internal issue field ``scope``. Re-exporting an
  unchanged run reproduces the identical package; if
  ``decision_package.json`` already exists with the same digest the
  file is left untouched, and with a different digest the export is
  refused as a conflict instead of silently overwriting.
- Publication is atomic (temp file + ``os.replace``).

Only ``APPROVED`` runs export.  ``REJECTED`` and every non-terminal
status are refused with the actual status named.  Cross-file
inconsistencies (draft vs comparison, gate vs log, unresolved
fact-check items, dangling claim references) are refused before
anything is written.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .schema import AuditStatus, ClaimItem, DisagreementIssue, PclPremise, without_v1_issue_scope
from .stage2_compare import DissentOriginal, FactCheckKind, Stage2Error, TopicConflict
from .stage3_ruling import (
    GATE_FILE,
    EvidenceRequest,
    GateEvent,
    GateState,
    Stage3Error,
    _load_comparison,
    _load_draft,
    _load_gate,
    _read_log,
    _stage3_session,
)

PACKAGE_FORMAT = "cross-audit.decision"
PACKAGE_VERSION = 2
PACKAGE_FILE = "decision_package.json"

#: Internal issue fields that must never enter the v1 external form.
#: ``scope`` was added by A2-1 (0a7431c) as an internal slot on
#: ``DisagreementIssue``; the v1 package format predates it.  Letting
#: it into the exported payload or the payload digest breaks
#: cross-version idempotency: an old package re-parsed by new code
#: gains the default ``"subtopic"`` key, its digest no longer
#: recomputes, and re-importing the same run's new package into PCL
#: raises RUN_CONFLICT.  The v1 external field set is therefore
#: frozen here: these fields are stripped from every v1
#: serialization and digest.
V1_ISSUE_INTERNAL_FIELDS = ("scope",)


class ExportError(Exception):
    """Export refused; nothing was written."""


class RulingInfo(BaseModel):
    """The human ruling, taken from the log's ``approved`` event."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["APPROVED"]
    machine_verdict: Literal["DRAFT"]
    human_approver: str
    approved_at: datetime
    approval_event_seq: int
    note: str = ""


class VerificationRecord(BaseModel):
    """One Fact-Check Queue item plus its human resolution."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    kind: FactCheckKind
    claim_ids: list[str]
    detail: str
    resolution: str


class Stage3Trail(BaseModel):
    """The full Stage 3 event chain with its canonical digest."""

    model_config = ConfigDict(extra="forbid")

    event_count: int
    events_sha256: str
    events: list[GateEvent]


class DecisionPackage(BaseModel):
    """The frozen v1 decision package for previously reviewed runs."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["cross-audit.decision"] = "cross-audit.decision"
    format_version: Literal[1] = 1
    run_id: str
    question: str
    ruling: RulingInfo
    opinion_advisor_ids: list[str]
    alias_map: dict[str, str]
    issues: list[DisagreementIssue]
    claims: list[ClaimItem]
    core_issue_ids: list[str]
    verification: list[VerificationRecord]
    evidence_requests: list[EvidenceRequest]
    stage3: Stage3Trail
    idempotency_key: str
    payload_sha256: str = ""


class DecisionPackageV2(DecisionPackage):
    """Approved evidence and exact PCL premise versions for one decision."""

    format_version: Literal[2] = PACKAGE_VERSION
    pcl_premises: list[PclPremise]
    no_pcl_premises: bool = False
    dissent_originals: list[DissentOriginal]
    topic_conflicts: list[TopicConflict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Canonical form and digests (PCL recomputes both with the same rules)
# ---------------------------------------------------------------------------


def canonical_bytes(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def idempotency_key_for(run_id: str) -> str:
    return f"cross-audit:decision:{_sha256_hex(run_id.encode('utf-8'))}"


def _strip_v1_internal_fields(body: dict) -> dict:
    """Remove internal-only fields from a serialized package body.

    Mutates and returns ``body``.  Only the issue objects carry
    internal fields today; everything else in the v1 form is
    external by construction.
    """

    for issue in body.get("issues", []):
        if isinstance(issue, dict):
            for field in V1_ISSUE_INTERNAL_FIELDS:
                issue.pop(field, None)
    return body


def _v1_external_body(package: DecisionPackage) -> dict:
    """The frozen v1 external serialization of ``package``."""

    return _strip_v1_internal_fields(package.model_dump(mode="json"))


def _external_body(package: DecisionPackage) -> dict:
    body = package.model_dump(mode="json")
    return without_v1_issue_scope(body) if package.format_version == 1 else body


def _payload_digest(package: DecisionPackage) -> str:
    return _digest_of_body(_external_body(package))


def _digest_of_body(body: dict) -> str:
    body = {key: value for key, value in body.items() if key != "payload_sha256"}
    return _sha256_hex(canonical_bytes(body))


# ---------------------------------------------------------------------------
# Package construction (all cross-file checks happen here)
# ---------------------------------------------------------------------------


def build_decision_package(run_dir: str | Path) -> DecisionPackage:
    """Build (but do not write) the decision package for a run."""

    run_dir = Path(run_dir)
    try:
        with _stage3_session(run_dir):
            return _build_decision_package(run_dir)
    except Stage3Error as exc:
        raise ExportError(str(exc)) from exc


def _build_decision_package(run_dir: Path) -> DecisionPackage:
    comparison = _load_comparison(run_dir, legacy_export=True)
    draft = _load_draft(run_dir, legacy_export=comparison.pcl_premises is None)
    events = _read_log(run_dir)

    if draft.status == AuditStatus.REJECTED:
        raise ExportError(f"run {draft.run_id} 已被驳回（REJECTED），不导出")
    if draft.status != AuditStatus.APPROVED:
        raise ExportError(
            f"run {draft.run_id} 尚未批准（当前状态 {draft.status.value}），"
            "只有 APPROVED 的结论可以导出"
        )
    approver = (draft.human_approver or "").strip()
    if not approver:
        raise ExportError("draft 缺少拍板人（human_approver 为空）")

    if not events:
        raise ExportError("stage3_log.jsonl 为空，无批准事件可依")
    for idx, event in enumerate(events):
        if event.seq != idx + 1:
            raise ExportError(
                f"事件链 seq 不连续：第 {idx + 1} 条实际 seq={event.seq}"
            )
    terminal = [
        e for e in events if e.action in ("approved", "rejected")
    ]
    if len(terminal) != 1 or terminal[0] is not events[-1]:
        raise ExportError("事件链必须恰以唯一的终态事件结尾")
    approval = events[-1]
    if approval.action != "approved" or (
        approval.draft_status_after != AuditStatus.APPROVED
    ):
        raise ExportError("事件链末尾不是有效的批准事件")
    if approval.actor != approver:
        raise ExportError(
            f"批准事件操作者 {approval.actor!r} 与 draft 拍板人 "
            f"{approver!r} 不一致"
        )

    if comparison.question != draft.question:
        raise ExportError("draft 与 comparison 的问题不一致")
    if draft.issues != comparison.issues:
        raise ExportError("draft 与 comparison 的议题清单不一致")

    gate_path = run_dir / GATE_FILE
    if gate_path.is_file():
        gate = _load_gate(run_dir, draft.run_id)
    elif not comparison.fact_check_queue and len(events) == 1:
        # Direct approval without any gate action (the historical
        # rule()-only path): the empty gate is derivable.
        gate = GateState(run_id=draft.run_id)
    else:
        raise ExportError(
            f"缺少 {GATE_FILE} 且无法由事件链推导（核查队列非空或"
            "事件不止批准一条），拒绝导出"
        )

    verification: list[VerificationRecord] = []
    queued_ids = {item.item_id for item in comparison.fact_check_queue}
    for item in comparison.fact_check_queue:
        resolution = gate.verification_resolutions.get(item.item_id, "")
        if not resolution.strip():
            raise ExportError(
                f"核查项 {item.item_id} 缺少人工结论，不可导出"
            )
        verification.append(
            VerificationRecord(
                item_id=item.item_id,
                kind=item.kind,
                claim_ids=list(item.claim_ids),
                detail=item.detail,
                resolution=resolution,
            )
        )
    extra = set(gate.verification_resolutions) - queued_ids
    if extra:
        raise ExportError(
            f"gate 中存在核查队列之外的结论：{sorted(extra)}"
        )

    for request in gate.evidence_requests:
        if not request.supplied or not (request.supplied_by or "").strip() \
                or not (request.supply_note or "").strip():
            raise ExportError(
                f"补证请求 {request.request_id} 尚未补齐，不可导出"
            )
        requested = any(
            e.action == "evidence_requested"
            and request.request_id in e.items
            for e in events
        )
        supplied = any(
            e.action == "evidence_supplied"
            and request.request_id in e.items
            for e in events
        )
        if not (requested and supplied):
            raise ExportError(
                f"补证请求 {request.request_id} 在事件链中找不到"
                "对应的请求/补齐事件"
            )

    claim_ids = [c.claim_id for c in comparison.claims]
    if len(set(claim_ids)) != len(claim_ids):
        raise ExportError("comparison 中 claim_id 重复")
    claim_id_set = set(claim_ids)
    issue_ids = [i.issue_id for i in comparison.issues]
    if len(set(issue_ids)) != len(issue_ids):
        raise ExportError("comparison 中 issue_id 重复")
    for issue in comparison.issues:
        dangling = [c for c in issue.claim_ids if c not in claim_id_set]
        if dangling:
            raise ExportError(
                f"议题 {issue.issue_id} 引用了不存在的主张：{dangling}"
            )
    for item in comparison.fact_check_queue:
        dangling = [c for c in item.claim_ids if c not in claim_id_set]
        if dangling:
            raise ExportError(
                f"核查项 {item.item_id} 引用了不存在的主张：{dangling}"
            )
    dangling_core = [
        i for i in comparison.core_issue_ids if i not in set(issue_ids)
    ]
    if dangling_core:
        raise ExportError(f"核心议题不在议题清单内：{dangling_core}")

    events_dump = [e.model_dump(mode="json") for e in events]
    package_type = DecisionPackage
    evidence_fields = {}
    if comparison.pcl_premises is not None:
        try:
            comparison.require_evidence()
        except Stage2Error as exc:
            raise ExportError(str(exc)) from exc
        if approval.items != [comparison.approval_evidence_ref()]:
            raise ExportError("Stage 2 evidence differs from the approved evidence")
        package_type = DecisionPackageV2
        evidence_fields = {
            "pcl_premises": comparison.pcl_premises,
            "no_pcl_premises": comparison.no_pcl_premises,
            "dissent_originals": comparison.dissent_originals,
            "topic_conflicts": comparison.topic_conflicts,
        }
    elif any(item.startswith("evidence_sha256:") for item in approval.items):
        raise ExportError("approved v2 evidence is missing from the comparison")
    package = package_type(
        run_id=draft.run_id,
        question=draft.question,
        ruling=RulingInfo(
            status="APPROVED",
            machine_verdict="DRAFT",
            human_approver=approver,
            approved_at=approval.at,
            approval_event_seq=approval.seq,
            note=approval.note,
        ),
        opinion_advisor_ids=list(draft.opinion_advisor_ids),
        alias_map=dict(comparison.alias_map),
        issues=list(comparison.issues),
        claims=list(comparison.claims),
        core_issue_ids=list(comparison.core_issue_ids),
        verification=verification,
        evidence_requests=list(gate.evidence_requests),
        stage3=Stage3Trail(
            event_count=len(events),
            events_sha256=_sha256_hex(canonical_bytes(events_dump)),
            events=events,
        ),
        idempotency_key=idempotency_key_for(draft.run_id),
        **evidence_fields,
    )
    package.payload_sha256 = _payload_digest(package)
    return package


# ---------------------------------------------------------------------------
# Publication (atomic; an identical existing package is left untouched)
# ---------------------------------------------------------------------------


def export_decision_package(
    run_dir: str | Path, out: str | Path | None = None
) -> tuple[Path, DecisionPackage, bool]:
    """Build and publish ``decision_package.json`` for an approved run.

    Returns (path, package, already_existed).  An existing file with
    the same payload digest is returned untouched; a different digest
    is a conflict and a corrupt file is an error — neither is ever
    silently overwritten.
    """

    run_dir = Path(run_dir)
    package = build_decision_package(run_dir)
    out_path = Path(out) if out is not None else run_dir / PACKAGE_FILE
    if out_path.is_file():
        try:
            raw = json.loads(out_path.read_text(encoding="utf-8"))
            version = raw["format_version"]
            if type(version) is not int or version not in (1, PACKAGE_VERSION):
                raise ValueError("未知决策包版本")
            frozen = without_v1_issue_scope(raw) if version == 1 else raw
            frozen_digest = _digest_of_body(frozen)
            if raw["payload_sha256"] not in (_digest_of_body(raw), frozen_digest):
                raise ValueError("payload_sha256 复算不一致")
            model = DecisionPackageV2 if version == PACKAGE_VERSION else DecisionPackage
            existing = model.model_validate(frozen)
        except Exception as exc:
            raise ExportError(
                f"既有 {out_path.name} 损坏，拒绝覆盖：{exc}"
            ) from exc
        stored = raw.get("payload_sha256", "")
        if frozen_digest == package.payload_sha256:
            return out_path, existing, True
        raise ExportError(
            f"run {package.run_id} 已导出过不同内容的决策包"
            f"（既有摘要 {stored[:12]}…，"
            f"本次 {package.payload_sha256[:12]}…），拒绝静默覆盖"
        )
    text = (
        json.dumps(
            _external_body(package),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path, package, False
