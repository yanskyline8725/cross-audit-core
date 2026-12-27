"""Tests for the Stage 3 human ruling gate (card A-07)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cross_audit.schema import (
    AuditStatus,
    ClaimItem,
    DecisionDraft,
    DisagreementCategory,
    DisagreementIssue,
)
from cross_audit.stage2_compare import (
    ComparisonResult,
    FactCheckItem,
    FactCheckKind,
)
from cross_audit.stage3_ruling import (
    RulingDecision,
    Stage3Error,
    gate_status,
    read_log,
    request_evidence,
    resolve_verification,
    rule,
    supply_evidence,
)


def _comparison(queue: list[FactCheckItem]) -> ComparisonResult:
    return ComparisonResult(
        question="q?",
        alias_map={"gpt": "Advisor-Alpha", "gemini": "Advisor-Beta"},
        claims=[
            ClaimItem(claim_id="alpha-1", advisor_id="gpt", text="断言一"),
            ClaimItem(claim_id="beta-1", advisor_id="gemini", text="断言二"),
        ],
        issues=[
            DisagreementIssue(
                issue_id="issue-1",
                category=DisagreementCategory.NEEDS_VERIFICATION,
                claim_ids=["alpha-1", "beta-1"],
                summary="数字口径冲突",
            )
        ],
        core_issue_ids=["issue-1"],
        fact_check_queue=queue,
        early_stop=False,
        early_stop_reason="queue not empty",
    )


def _make_run(
    tmp_path: Path,
    *,
    status: AuditStatus,
    queue: list[FactCheckItem] | None = None,
) -> Path:
    run_dir = tmp_path / "run-1"
    run_dir.mkdir()
    draft = DecisionDraft(run_id="run-1", question="q?")
    # Walk the legal chain up to the requested status.
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    draft.transition_to(AuditStatus.COMPARED)
    if status in (AuditStatus.NEEDS_VERIFICATION, AuditStatus.READY_FOR_REVIEW):
        draft.transition_to(AuditStatus.NEEDS_VERIFICATION)
    if status == AuditStatus.READY_FOR_REVIEW:
        draft.transition_to(AuditStatus.READY_FOR_REVIEW)
    assert draft.status == status
    (run_dir / "decision_draft.json").write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "stage2_comparison.json").write_text(
        _comparison(queue or []).model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _draft_status(run_dir: Path) -> AuditStatus:
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    return draft.status


_QUEUE = [
    FactCheckItem(
        item_id="fc-1",
        kind=FactCheckKind.CONTRADICTORY_NUMBERS,
        claim_ids=["alpha-1", "beta-1"],
        detail="两边数字不一致",
    ),
    FactCheckItem(
        item_id="fc-2",
        kind=FactCheckKind.STRONG_ASSERTION_NO_EVIDENCE,
        claim_ids=["alpha-1"],
        detail="强断言无证据",
    ),
]


# --- verification resolution ------------------------------------------------


def test_resolve_verification_advances_to_ready(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path, status=AuditStatus.NEEDS_VERIFICATION, queue=_QUEUE
    )
    event = resolve_verification(
        run_dir,
        actor="boss",
        resolutions={"fc-1": "查原文为 18/18", "fc-2": "已补出处链接"},
    )
    assert event.action == "verification_resolved"
    assert event.draft_status_after == AuditStatus.READY_FOR_REVIEW
    assert _draft_status(run_dir) == AuditStatus.READY_FOR_REVIEW
    info = gate_status(run_dir)
    assert info["fact_check_open"] == []


def test_resolve_verification_partial_is_refused(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path, status=AuditStatus.NEEDS_VERIFICATION, queue=_QUEUE
    )
    with pytest.raises(Stage3Error, match="fc-2"):
        resolve_verification(
            run_dir, actor="boss", resolutions={"fc-1": "查过了"}
        )
    assert _draft_status(run_dir) == AuditStatus.NEEDS_VERIFICATION
    assert read_log(run_dir) == []


def test_resolve_verification_unknown_item_is_refused(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path, status=AuditStatus.NEEDS_VERIFICATION, queue=_QUEUE
    )
    with pytest.raises(Stage3Error, match="unknown"):
        resolve_verification(
            run_dir,
            actor="boss",
            resolutions={"fc-1": "a", "fc-2": "b", "fc-9": "c"},
        )


def test_resolve_verification_wrong_status_is_refused(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, status=AuditStatus.READY_FOR_REVIEW)
    with pytest.raises(Stage3Error, match="NEEDS_VERIFICATION"):
        resolve_verification(run_dir, actor="boss", resolutions={})


def test_resolve_verification_empty_queue_advances(tmp_path: Path) -> None:
    # Draft is NEEDS_VERIFICATION only because of an NV issue; the
    # queue is empty, so an empty resolution set clears the gate.
    run_dir = _make_run(
        tmp_path, status=AuditStatus.NEEDS_VERIFICATION, queue=[]
    )
    resolve_verification(run_dir, actor="boss", resolutions={})
    assert _draft_status(run_dir) == AuditStatus.READY_FOR_REVIEW


# --- evidence send-back -----------------------------------------------------


def test_evidence_round_trip_blocks_and_restores_ruling(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, status=AuditStatus.READY_FOR_REVIEW)
    event = request_evidence(run_dir, actor="boss", detail="补 Q7 原始跑分")
    assert event.draft_status_after == AuditStatus.NEEDS_VERIFICATION
    assert _draft_status(run_dir) == AuditStatus.NEEDS_VERIFICATION

    with pytest.raises(Stage3Error, match="READY_FOR_REVIEW"):
        rule(run_dir, actor="boss", decision=RulingDecision.APPROVE)

    event = supply_evidence(
        run_dir, actor="clerk", request_id="ev-1", note="跑分存档路径已附"
    )
    assert event.draft_status_after == AuditStatus.READY_FOR_REVIEW
    assert _draft_status(run_dir) == AuditStatus.READY_FOR_REVIEW

    log = read_log(run_dir)
    assert [e.action for e in log] == [
        "evidence_requested",
        "evidence_supplied",
    ]
    assert [e.seq for e in log] == [1, 2]


def test_supply_unknown_or_duplicate_request_is_refused(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, status=AuditStatus.READY_FOR_REVIEW)
    request_evidence(run_dir, actor="boss", detail="补证")
    with pytest.raises(Stage3Error, match="unknown evidence request"):
        supply_evidence(
            run_dir, actor="clerk", request_id="ev-9", note="x"
        )
    supply_evidence(run_dir, actor="clerk", request_id="ev-1", note="已补")
    request_evidence(run_dir, actor="boss", detail="再补一项")
    with pytest.raises(Stage3Error, match="already supplied"):
        supply_evidence(
            run_dir, actor="clerk", request_id="ev-1", note="重复提交"
        )


def test_request_evidence_requires_ready(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path, status=AuditStatus.NEEDS_VERIFICATION, queue=_QUEUE
    )
    with pytest.raises(Stage3Error, match="READY_FOR_REVIEW"):
        request_evidence(run_dir, actor="boss", detail="补证")


# --- ruling -----------------------------------------------------------------


def test_approve_sets_human_approver_and_is_terminal(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, status=AuditStatus.READY_FOR_REVIEW)
    event = rule(
        run_dir, actor="boss", decision=RulingDecision.APPROVE, note="同意"
    )
    assert event.action == "approved"
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    assert draft.status == AuditStatus.APPROVED
    assert draft.human_approver == "boss"
    with pytest.raises(Stage3Error, match="READY_FOR_REVIEW"):
        rule(run_dir, actor="boss", decision=RulingDecision.REJECT)


def test_reject_records_rejected(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, status=AuditStatus.READY_FOR_REVIEW)
    event = rule(run_dir, actor="boss", decision=RulingDecision.REJECT)
    assert event.action == "rejected"
    assert _draft_status(run_dir) == AuditStatus.REJECTED


def test_rule_from_verification_is_refused(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path, status=AuditStatus.NEEDS_VERIFICATION, queue=_QUEUE
    )
    with pytest.raises(Stage3Error, match="READY_FOR_REVIEW"):
        rule(run_dir, actor="boss", decision=RulingDecision.APPROVE)


def test_empty_actor_is_refused_everywhere(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, status=AuditStatus.READY_FOR_REVIEW)
    with pytest.raises(Stage3Error, match="actor"):
        rule(run_dir, actor="  ", decision=RulingDecision.APPROVE)
    with pytest.raises(Stage3Error, match="actor"):
        request_evidence(run_dir, actor="", detail="补证")


def test_full_gate_journey_is_traceable(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path, status=AuditStatus.NEEDS_VERIFICATION, queue=_QUEUE
    )
    resolve_verification(
        run_dir,
        actor="clerk",
        resolutions={"fc-1": "已核", "fc-2": "已核"},
    )
    request_evidence(run_dir, actor="boss", detail="再补决策快照")
    supply_evidence(
        run_dir, actor="clerk", request_id="ev-1", note="快照已附"
    )
    rule(run_dir, actor="boss", decision=RulingDecision.APPROVE)

    log = read_log(run_dir)
    assert [e.action for e in log] == [
        "verification_resolved",
        "evidence_requested",
        "evidence_supplied",
        "approved",
    ]
    assert [e.seq for e in log] == [1, 2, 3, 4]
    raw_lines = (
        (run_dir / "stage3_log.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(raw_lines) == 4
    for line in raw_lines:
        json.loads(line)  # every line is a self-contained JSON event
    info = gate_status(run_dir)
    assert info["draft_status"] == "APPROVED"
    assert info["events"] == 4
