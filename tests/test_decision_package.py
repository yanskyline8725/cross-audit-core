"""Tests for the Stage 3 decision package export (card A-08)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cross_audit.__main__ import main
from cross_audit.decision_package import (
    ExportError,
    build_decision_package,
    canonical_bytes,
    export_decision_package,
    idempotency_key_for,
)
from cross_audit.schema import (
    AuditStatus,
    ClaimItem,
    DecisionDraft,
    DisagreementCategory,
    DisagreementIssue,
    SourceRef,
)
from cross_audit.stage2_compare import (
    ComparisonResult,
    FactCheckItem,
    FactCheckKind,
)
from cross_audit.stage3_ruling import (
    RulingDecision,
    request_evidence,
    resolve_verification,
    rule,
    supply_evidence,
)

_REF = SourceRef(
    vault_id="kb",
    relative_path="notes/a.md",
    heading_path=["一、背景"],
    line_start=3,
    line_end=5,
    content_sha256="a" * 64,
)

_QUEUE = [
    FactCheckItem(
        item_id="fc-1",
        kind=FactCheckKind.CONTRADICTORY_NUMBERS,
        claim_ids=["alpha-1", "beta-1"],
        detail="两边数字不一致",
    )
]


def _comparison(queue: list[FactCheckItem]) -> ComparisonResult:
    return ComparisonResult(
        question="q?",
        alias_map={"gpt": "Advisor-Alpha", "gemini": "Advisor-Beta"},
        claims=[
            ClaimItem(
                claim_id="alpha-1",
                advisor_id="gpt",
                text="断言一",
                evidence=[_REF],
                is_strong_assertion=True,
            ),
            ClaimItem(claim_id="beta-1", advisor_id="gemini", text="断言二"),
        ],
        issues=[
            DisagreementIssue(
                issue_id="issue-1",
                category=DisagreementCategory.NEEDS_VERIFICATION,
                claim_ids=["alpha-1", "beta-1"],
                summary="数字口径冲突",
                evidence=[_REF],
            ),
            DisagreementIssue(
                issue_id="issue-2",
                category=DisagreementCategory.CONSENSUS,
                claim_ids=["beta-1"],
                summary="顺序一致",
            ),
        ],
        core_issue_ids=["issue-1"],
        fact_check_queue=queue,
        early_stop=False,
        early_stop_reason="",
    )


def _make_run(
    tmp_path: Path,
    *,
    run_id: str = "run-1",
    question: str = "q?",
    queue: list[FactCheckItem] | None = None,
    status: AuditStatus = AuditStatus.NEEDS_VERIFICATION,
) -> Path:
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)
    comparison = _comparison(queue if queue is not None else list(_QUEUE))
    if question != "q?":
        comparison = comparison.model_copy(update={"question": question})
    draft = DecisionDraft(
        run_id=run_id,
        question=question,
        opinion_advisor_ids=["gpt", "gemini"],
        issues=list(comparison.issues),
    )
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    draft.transition_to(AuditStatus.COMPARED)
    draft.transition_to(status)
    (run_dir / "decision_draft.json").write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "stage2_comparison.json").write_text(
        comparison.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return run_dir


def _approve(run_dir: Path, *, with_evidence: bool = False) -> None:
    resolve_verification(
        run_dir, actor="boss", resolutions={"fc-1": "以源码为准"}
    )
    if with_evidence:
        request_evidence(run_dir, actor="boss", detail="补原始跑分")
        supply_evidence(
            run_dir, actor="clerk", request_id="ev-1", note="跑分已附"
        )
    rule(
        run_dir,
        actor="boss",
        decision=RulingDecision.APPROVE,
        note="按收敛结论执行",
    )


# --- happy path ---------------------------------------------------------------


def test_export_approved_run_full_chain(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    _approve(run_dir, with_evidence=True)
    package = build_decision_package(run_dir)
    assert package.run_id == "run-1"
    assert package.question == "q?"
    assert package.ruling.human_approver == "boss"
    assert package.ruling.note == "按收敛结论执行"
    assert package.ruling.approval_event_seq == package.stage3.event_count
    approved_event = package.stage3.events[-1]
    assert package.ruling.approved_at == approved_event.at
    assert package.idempotency_key == idempotency_key_for("run-1")
    assert [v.item_id for v in package.verification] == ["fc-1"]
    assert package.verification[0].resolution == "以源码为准"
    assert [r.request_id for r in package.evidence_requests] == ["ev-1"]
    assert package.claims[0].evidence[0].content_sha256 == "a" * 64
    # Digests recompute from the frozen v1 external form (internal
    # issue fields such as ``scope`` are stripped — see
    # V1_ISSUE_INTERNAL_FIELDS).
    from cross_audit.decision_package import _v1_external_body

    body = _v1_external_body(package)
    digest = body.pop("payload_sha256")
    import hashlib

    assert hashlib.sha256(canonical_bytes(body)).hexdigest() == digest
    assert package.payload_sha256 == digest


def test_export_writes_file_and_reexport_is_untouched(
    tmp_path: Path,
) -> None:
    run_dir = _make_run(tmp_path)
    _approve(run_dir)
    path, package, existed = export_decision_package(run_dir)
    assert not existed
    assert path.name == "decision_package.json"
    first_bytes = path.read_bytes()
    path2, package2, existed2 = export_decision_package(run_dir)
    assert existed2
    assert path2 == path
    assert path.read_bytes() == first_bytes
    assert package2.payload_sha256 == package.payload_sha256


def test_direct_approval_without_gate_file_still_exports(
    tmp_path: Path,
) -> None:
    run_dir = _make_run(
        tmp_path, queue=[], status=AuditStatus.READY_FOR_REVIEW
    )
    rule(run_dir, actor="boss", decision=RulingDecision.APPROVE)
    # rule() now persists the empty gate; remove it to simulate the
    # historical run layout and rely on the derivation path.
    (run_dir / "stage3_gate.json").unlink()
    package = build_decision_package(run_dir)
    assert package.verification == []
    assert package.ruling.human_approver == "boss"


# --- refusals -----------------------------------------------------------------


def test_rejected_run_refused(tmp_path: Path) -> None:
    run_dir = _make_run(
        tmp_path, queue=[], status=AuditStatus.READY_FOR_REVIEW
    )
    rule(run_dir, actor="boss", decision=RulingDecision.REJECT)
    with pytest.raises(ExportError, match="REJECTED"):
        build_decision_package(run_dir)


def test_unapproved_run_refused(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    with pytest.raises(ExportError, match="NEEDS_VERIFICATION"):
        build_decision_package(run_dir)


def test_unresolved_verification_blocks_export(tmp_path: Path) -> None:
    # A run whose queue was never resolved can never reach APPROVED,
    # so the export refusal surfaces as the non-terminal status.
    run_dir = _make_run(tmp_path)
    with pytest.raises(ExportError):
        export_decision_package(run_dir)
    assert not (run_dir / "decision_package.json").exists()


def test_tampered_existing_package_refused(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    _approve(run_dir)
    path, _package, _ = export_decision_package(run_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["question"] = "被改过的问题"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ExportError, match="复算不一致|拒绝覆盖"):
        export_decision_package(run_dir)


def test_conflicting_reexport_refused(tmp_path: Path) -> None:
    run_a = _make_run(tmp_path / "a", run_id="run-1", question="q?")
    _approve(run_a)
    out = tmp_path / "shared.json"
    export_decision_package(run_a, out)
    run_b = _make_run(tmp_path / "b", run_id="run-1", question="另一个问题")
    resolve_verification(
        run_b, actor="boss", resolutions={"fc-1": "以源码为准"}
    )
    rule(run_b, actor="boss", decision=RulingDecision.APPROVE)
    with pytest.raises(ExportError, match="不同内容"):
        export_decision_package(run_b, out)


def test_dangling_claim_reference_refused(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    comparison = ComparisonResult.model_validate_json(
        (run_dir / "stage2_comparison.json").read_text(encoding="utf-8")
    )
    broken = comparison.model_copy(
        update={
            "issues": [
                comparison.issues[0].model_copy(
                    update={"claim_ids": ["ghost-1"]}
                ),
                comparison.issues[1],
            ]
        }
    )
    (run_dir / "stage2_comparison.json").write_text(
        broken.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    draft = draft.model_copy(update={"issues": list(broken.issues)})
    (run_dir / "decision_draft.json").write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    _approve(run_dir)
    with pytest.raises(ExportError, match="不存在的主张"):
        build_decision_package(run_dir)


def test_cli_export_decision(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    _approve(run_dir)
    assert main(["export-decision", "--run", str(run_dir)]) == 0
    assert (run_dir / "decision_package.json").is_file()
    assert main(["export-decision", "--run", str(run_dir)]) == 0


# --- v1 external-field freeze (risk 5) ---------------------------------------
#
# ``scope`` is an internal A2-1 slot on DisagreementIssue.  It must
# not enter the v1 exported payload or digest, or packages exported
# before/after A2-1 stop recomputing to the same digest and PCL
# re-import of the same run raises RUN_CONFLICT.


def test_exported_file_carries_no_scope(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    _approve(run_dir)
    path, _package, _ = export_decision_package(run_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["issues"], "fixture must carry issues"
    for issue in data["issues"]:
        assert "scope" not in issue


def test_scope_value_does_not_change_digest(tmp_path: Path) -> None:
    # Same package, issues carrying different internal scope values
    # -> identical v1 digest (scope is internal only).  Compared on
    # one built package: two separately approved runs would differ
    # in approval timestamps and legitimately digest differently.
    from cross_audit.decision_package import _payload_digest

    run_dir = _make_run(tmp_path)
    _approve(run_dir)
    package = build_decision_package(run_dir)
    rescoped = package.model_copy(
        update={
            "issues": [
                i.model_copy(update={"scope": "verdict"})
                for i in package.issues
            ]
        }
    )
    assert _payload_digest(rescoped) == package.payload_sha256


@pytest.mark.parametrize("digest_generation", ["pre_freeze", "frozen"])
def test_v1_reexport_accepts_scoped_historical_run_and_package(tmp_path, digest_generation):
    import hashlib

    run_dir = _make_run(tmp_path)
    _approve(run_dir)
    path, package, _ = export_decision_package(run_dir)
    historic = json.loads(path.read_bytes())
    assert all("scope" not in issue for issue in historic["issues"])
    for item_path in (path, run_dir / "decision_draft.json", run_dir / "stage2_comparison.json"):
        body = json.loads(item_path.read_bytes())
        for issue in body["issues"]:
            issue["scope"] = "subtopic"
        if item_path == path and digest_generation == "pre_freeze":
            body.pop("payload_sha256")
            body["payload_sha256"] = hashlib.sha256(canonical_bytes(body)).hexdigest()
        item_path.write_bytes(canonical_bytes(body))
    original_bytes = path.read_bytes()

    actual_path, prior, existed = export_decision_package(run_dir)
    assert existed and actual_path == path
    assert prior.payload_sha256 == json.loads(original_bytes)["payload_sha256"]
    assert path.read_bytes() == original_bytes

    frozen_path, frozen, existed = export_decision_package(run_dir, out=run_dir / "frozen.json")
    assert not existed and frozen.payload_sha256 == package.payload_sha256
    assert json.loads(frozen_path.read_bytes()) == historic


def test_v1_scoped_history_still_rejects_payload_tampering(tmp_path):
    run_dir = _make_run(tmp_path)
    _approve(run_dir)
    path, _, _ = export_decision_package(run_dir)
    broken = json.loads(path.read_bytes())
    broken["issues"][0].update(scope="subtopic", summary="tampered")
    path.write_bytes(canonical_bytes(broken))
    with pytest.raises(ExportError, match="payload_sha256"):
        export_decision_package(run_dir)
