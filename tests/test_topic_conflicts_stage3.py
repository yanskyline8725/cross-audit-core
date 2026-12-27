"""Stage 2 topic conflicts carried through human ruling and export."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from cross_audit.decision_package import _payload_digest, export_decision_package
from cross_audit.schema import (
    AuditInput,
    AuditStatus,
    DecisionDraft,
    DisagreementCategory,
    ModelOpinion,
    SourceRefV2,
)
from cross_audit.stage2_compare import ComparisonResult, apply_comparison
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
from cross_audit.stage2_union import TopicConflict


_CONFLICT_KEY = "codex:issue-1|opencode:issue-1"
_CONFLICT_NOTE = "按不同前提处理"
_QUEUE_ID = "opencode:fc-1"
_QUEUE_NOTE = "已核对原始跑分"


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    opinions_dir = tmp_path / "opinions"
    opinions_dir.mkdir()
    draft = DecisionDraft(
        run_id=tmp_path.name,
        question="Q7 跑分是否已经满分？",
        opinion_advisor_ids=["gpt", "gemini"],
    )
    for advisor_id in draft.opinion_advisor_ids:
        text = f"{advisor_id} 的意见：Q7 跑分为 18/18。"
        opinion = ModelOpinion(
            advisor_id=advisor_id,
            model_label=advisor_id,
            raw_markdown=text,
            content_sha256=hashlib.sha256(text.encode()).hexdigest(),
            imported_via="manual",
        )
        (opinions_dir / f"{advisor_id}.json").write_text(
            opinion.model_dump_json(), encoding="utf-8"
        )
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    (tmp_path / "decision_draft.json").write_text(draft.model_dump_json(), encoding="utf-8")
    source = SourceRefV2(
        vault_id="vault",
        relative_path="k9.md",
        heading_path=[],
        line_start=1,
        line_end=1,
        content_sha256="a" * 64,
        source_hash="a" * 64,
        trust="untrusted_external",
    )
    audit_input = AuditInput(
        run_id=draft.run_id,
        question=draft.question,
        context_sources=[source],
        no_pcl_premises=True,
    )
    (tmp_path / "audit_input.json").write_text(audit_input.model_dump_json(), encoding="utf-8")
    return tmp_path


def _channel(
    category: DisagreementCategory, *, queued: bool = False,
) -> Callable[[str], str]:
    refs = ["Alpha-1", "Beta-1"]
    raw = {
        "claims": [
            {
                "id": ref, "side": side, "text": "Q7 跑分为 18/18", "source_numbers": [1],
            }
            for ref, side in zip(refs, ("Alpha", "Beta"))
        ],
        "issues": [
            {
                "category": category, "summary": "核对 Q7 跑分是否为 18/18",
                "core": True, "claim_refs": refs,
            },
        ],
        "fact_check": [],
    }
    if queued:
        raw["fact_check"].append({
            "kind": "CONTRADICTORY_NUMBERS", "detail": "核对原始跑分", "claim_refs": refs,
        })
    output = json.dumps(raw, ensure_ascii=False)
    return lambda _: output


def _compare_conflict(run_dir: Path, *, queued: bool = False) -> ComparisonResult:
    return apply_comparison(run_dir, {
        "codex": _channel(DisagreementCategory.CONSENSUS),
        "opencode": _channel(DisagreementCategory.PREMISE_DIFF, queued=queued),
    })


def _make_review_ready(run_dir: Path) -> None:
    path = run_dir / "decision_draft.json"
    draft = DecisionDraft.model_validate_json(path.read_bytes())
    # Simulate a draft already marked ready while a conflict is still open.
    draft.transition_to(AuditStatus.READY_FOR_REVIEW)
    path.write_text(draft.model_dump_json(), encoding="utf-8")


def test_union_persists_topic_conflict_and_requires_verification(run_dir: Path) -> None:
    result = _compare_conflict(run_dir)
    assert result.fact_check_queue == []
    assert result.missing_evidence_claim_ids == []
    assert {issue.category for issue in result.issues} == {
        DisagreementCategory.CONSENSUS, DisagreementCategory.PREMISE_DIFF,
    }
    saved = json.loads((run_dir / "stage2_comparison.json").read_bytes())
    assert saved["topic_conflicts"] == [{
        "left_channel": "codex",
        "left_issue_id": "issue-1",
        "left_category": "CONSENSUS",
        "right_channel": "opencode",
        "right_issue_id": "issue-1",
        "right_category": "PREMISE_DIFF",
        "adjudicated_category": "PREMISE_DIFF",
    }]
    assert isinstance(result.topic_conflicts[0], TopicConflict)
    draft = DecisionDraft.model_validate_json((run_dir / "decision_draft.json").read_bytes())
    assert draft.status == AuditStatus.NEEDS_VERIFICATION


def test_resolve_verification_requires_notes_for_queue_and_conflicts(run_dir: Path) -> None:
    _compare_conflict(run_dir, queued=True)
    with pytest.raises(Stage3Error) as missing:
        resolve_verification(run_dir, actor="reviewer", resolutions={})
    assert _QUEUE_ID in str(missing.value)
    assert _CONFLICT_KEY in str(missing.value)
    resolutions = {_QUEUE_ID: _QUEUE_NOTE}
    with pytest.raises(Stage3Error, match=re.escape(_CONFLICT_KEY)):
        resolve_verification(run_dir, actor="reviewer", resolutions=resolutions)
    with pytest.raises(Stage3Error, match=re.escape(_CONFLICT_KEY)):
        resolve_verification(
            run_dir, actor="reviewer", resolutions={**resolutions, _CONFLICT_KEY: "  "}
        )
    resolutions[_CONFLICT_KEY] = _CONFLICT_NOTE
    with pytest.raises(Stage3Error, match=r"unknown.*typo"):
        resolve_verification(
            run_dir, actor="reviewer", resolutions={**resolutions, "typo": "unknown key"}
        )
    assert read_log(run_dir) == []
    assert gate_status(run_dir)["topic_conflicts_open"] == [_CONFLICT_KEY]

    event = resolve_verification(run_dir, actor="reviewer", resolutions=resolutions)
    assert event.items == [_QUEUE_ID, _CONFLICT_KEY]
    assert f"{_QUEUE_ID}: {_QUEUE_NOTE}" in event.note
    assert f"{_CONFLICT_KEY}: {_CONFLICT_NOTE}" in event.note
    assert event.draft_status_after == AuditStatus.READY_FOR_REVIEW
    gate = json.loads((run_dir / "stage3_gate.json").read_bytes())
    assert gate["verification_resolutions"] == {_QUEUE_ID: _QUEUE_NOTE}
    assert gate["conflict_resolutions"] == {_CONFLICT_KEY: _CONFLICT_NOTE}
    assert gate_status(run_dir)["topic_conflicts_open"] == []
    assert rule(run_dir, actor="reviewer", decision=RulingDecision.APPROVE).action == "approved"


@pytest.mark.parametrize("decision", list(RulingDecision))
def test_rule_refuses_open_conflict_even_when_draft_is_ready(
    run_dir: Path, decision: RulingDecision,
) -> None:
    _compare_conflict(run_dir)
    _make_review_ready(run_dir)
    with pytest.raises(Stage3Error, match="topic conflicts"):
        rule(run_dir, actor="reviewer", decision=decision)


def test_supplying_evidence_leaves_unresolved_conflict_blocking_review(run_dir: Path) -> None:
    _compare_conflict(run_dir)
    _make_review_ready(run_dir)
    request = request_evidence(run_dir, actor="reviewer", detail="补原始跑分")
    event = supply_evidence(
        run_dir, actor="clerk", request_id=request.items[0], note="跑分已附",
    )
    assert event.draft_status_after == AuditStatus.NEEDS_VERIFICATION


def test_single_channel_empty_queue_can_still_advance(run_dir: Path) -> None:
    result = apply_comparison(run_dir, _channel(DisagreementCategory.NEEDS_VERIFICATION))
    assert result.topic_conflicts == result.fact_check_queue == []
    assert gate_status(run_dir)["draft_status"] == "NEEDS_VERIFICATION"
    event = resolve_verification(run_dir, actor="reviewer", resolutions={})
    assert event.draft_status_after == AuditStatus.READY_FOR_REVIEW


@pytest.mark.parametrize("has_comparison", [True, False])
def test_gate_status_accepts_legacy_or_absent_comparison(
    run_dir: Path, has_comparison: bool,
) -> None:
    if has_comparison:
        (run_dir / "stage2_comparison.json").write_text(
            json.dumps({"question": "Q7 跑分是否已经满分？", "alias_map": {}}),
            encoding="utf-8",
        )
    assert gate_status(run_dir)["topic_conflicts_open"] == []


def test_v2_export_includes_topic_conflicts_in_payload_digest(run_dir: Path) -> None:
    result = _compare_conflict(run_dir)
    resolve_verification(
        run_dir, actor="reviewer", resolutions={_CONFLICT_KEY: _CONFLICT_NOTE},
    )
    rule(run_dir, actor="reviewer", decision=RulingDecision.APPROVE)

    path, package, _ = export_decision_package(run_dir)
    body = json.loads(path.read_bytes())
    assert body["format_version"] == 2
    assert body["topic_conflicts"] == [
        conflict.model_dump(mode="json") for conflict in result.topic_conflicts
    ]
    assert body["payload_sha256"] == _payload_digest(package)
    without_conflicts = package.model_copy(update={"topic_conflicts": []})
    assert _payload_digest(without_conflicts) != body["payload_sha256"]
