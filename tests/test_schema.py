"""Acceptance tests for the core schema and audit state machine."""

import hashlib
import json

import pytest
from pydantic import ValidationError

import cross_audit
from cross_audit import (
    AuditInput,
    AuditStatus,
    ClaimItem,
    DecisionDraft,
    DisagreementCategory,
    DisagreementIssue,
    IllegalTransitionError,
    ModelOpinion,
    SourceRef,
)

SHA_ZERO = "0" * 64


def make_source_ref(**overrides):
    data = {
        "vault_id": "jvault-main",
        "relative_path": "architecture/01-ingestion.md",
        "heading_path": ["第一章", "1.2 接入层"],
        "line_start": 42,
        "line_end": 57,
        "content_sha256": SHA_ZERO,
    }
    data.update(overrides)
    return data


def make_draft(**overrides):
    data = {"run_id": "run-001", "question": "是否采用双写迁移？"}
    data.update(overrides)
    return DecisionDraft(**data)


def test_package_exports_and_version():
    assert cross_audit.__version__ == "0.1.0"
    for name in (
        "SourceRef",
        "AuditInput",
        "ModelOpinion",
        "ClaimItem",
        "DisagreementIssue",
        "DisagreementCategory",
        "DecisionDraft",
        "AuditStatus",
        "IllegalTransitionError",
    ):
        assert hasattr(cross_audit, name)


# ---------------------------------------------------------------------------
# Missing required fields (failure type)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_field",
    [
        "vault_id",
        "relative_path",
        "heading_path",
        "line_start",
        "line_end",
        "content_sha256",
    ],
)
def test_sourceref_requires_every_contract_field(missing_field):
    data = make_source_ref()
    del data[missing_field]
    with pytest.raises(ValidationError):
        SourceRef(**data)


def test_model_opinion_requires_raw_markdown():
    data = {
        "advisor_id": "gpt-web",
        "model_label": "GPT Web",
        "content_sha256": SHA_ZERO,
    }
    with pytest.raises(ValidationError):
        ModelOpinion(**data)


def test_disagreement_issue_requires_category():
    data = {
        "issue_id": "issue-1",
        "claim_ids": ["claim-1"],
        "summary": "路线取舍不同",
    }
    with pytest.raises(ValidationError):
        DisagreementIssue(**data)


# ---------------------------------------------------------------------------
# Field constraints (failure / boundary type)
# ---------------------------------------------------------------------------


def test_source_ref_accepts_single_line_and_empty_heading_path():
    ref = SourceRef(**make_source_ref(heading_path=[], line_start=1, line_end=1))
    assert ref.heading_path == []
    assert ref.line_end == ref.line_start


def test_line_start_zero_rejected():
    with pytest.raises(ValidationError):
        SourceRef(**make_source_ref(line_start=0))


def test_line_end_before_line_start_rejected():
    with pytest.raises(ValidationError):
        SourceRef(**make_source_ref(line_start=10, line_end=9))


@pytest.mark.parametrize(
    "bad_sha",
    [
        "a" * 63,
        "a" * 65,
        "g" * 64,
        "A" * 64,
        "0" * 64 + "\n",
    ],
)
def test_content_sha256_must_be_64_lowercase_hex(bad_sha):
    with pytest.raises(ValidationError):
        SourceRef(**make_source_ref(content_sha256=bad_sha))


@pytest.mark.parametrize(
    "bad_sha",
    ["a" * 63, "A" * 64, "g" * 64],
)
def test_model_opinion_content_sha256_format(bad_sha):
    with pytest.raises(ValidationError):
        ModelOpinion(
            advisor_id="gemini-web",
            model_label="Gemini Web",
            raw_markdown="answer",
            content_sha256=bad_sha,
        )


def test_invalid_disagreement_category_rejected():
    with pytest.raises(ValidationError):
        DisagreementIssue(
            issue_id="issue-1",
            category="NOT_A_CATEGORY",
            claim_ids=["claim-1"],
            summary="摘要",
        )


def test_disagreement_issue_requires_at_least_one_claim_id():
    with pytest.raises(ValidationError):
        DisagreementIssue(
            issue_id="issue-1",
            category=DisagreementCategory.CONSENSUS,
            claim_ids=[],
            summary="摘要",
        )


def test_extra_fields_are_forbidden():
    with pytest.raises(ValidationError):
        SourceRef(**make_source_ref(unexpected="nope"))
    with pytest.raises(ValidationError):
        ModelOpinion(
            advisor_id="gpt-web",
            model_label="GPT Web",
            raw_markdown="x",
            content_sha256=SHA_ZERO,
            unexpected="nope",
        )
    with pytest.raises(ValidationError):
        DecisionDraft(
            run_id="run-001",
            question="q",
            unexpected="nope",
        )


def test_empty_required_strings_rejected():
    with pytest.raises(ValidationError):
        SourceRef(**make_source_ref(vault_id=""))
    with pytest.raises(ValidationError):
        SourceRef(**make_source_ref(relative_path=""))
    with pytest.raises(ValidationError):
        AuditInput(run_id="", question="q")
    with pytest.raises(ValidationError):
        AuditInput(run_id="r", question="")
    with pytest.raises(ValidationError):
        ClaimItem(claim_id="", advisor_id="gpt-web", text="t")
    with pytest.raises(ValidationError):
        ClaimItem(claim_id="c", advisor_id="gpt-web", text="")
    with pytest.raises(ValidationError):
        DisagreementIssue(
            issue_id="",
            category=DisagreementCategory.CONSENSUS,
            claim_ids=["c"],
            summary="s",
        )
    with pytest.raises(ValidationError):
        DisagreementIssue(
            issue_id="i",
            category=DisagreementCategory.CONSENSUS,
            claim_ids=["c"],
            summary="",
        )
    with pytest.raises(ValidationError):
        DecisionDraft(run_id="", question="q")
    with pytest.raises(ValidationError):
        DecisionDraft(run_id="r", question="")


def test_relative_path_must_use_forward_slashes():
    with pytest.raises(ValidationError):
        SourceRef(**make_source_ref(relative_path="architecture\\01.md"))


def test_model_opinion_imported_via_literal():
    with pytest.raises(ValidationError):
        ModelOpinion(
            advisor_id="gpt-web",
            model_label="GPT Web",
            raw_markdown="x",
            content_sha256=SHA_ZERO,
            imported_via="browser",
        )

    opinion = ModelOpinion(
        advisor_id="gpt-web",
        model_label="GPT Web",
        raw_markdown="x",
        content_sha256=SHA_ZERO,
    )
    assert opinion.imported_via == "manual"
    assert opinion.source_ref is None


def test_model_opinion_hash_roundtrip_example():
    raw = "# 答复\n\n建议先做双写迁移。"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    opinion = ModelOpinion(
        advisor_id="agy",
        model_label="Agy CLI",
        raw_markdown=raw,
        content_sha256=digest,
        imported_via="cli",
    )
    assert opinion.content_sha256 == digest
    assert opinion.raw_markdown == raw


def test_audit_input_defaults():
    audit_input = AuditInput(run_id="run-001", question="q")
    assert audit_input.context_sources == []
    assert audit_input.created_at.tzinfo is not None
    assert audit_input.created_at.utcoffset().total_seconds() == 0


def test_claim_and_issue_defaults():
    claim = ClaimItem(claim_id="c-1", advisor_id="gpt-web", text="主张")
    assert claim.evidence == []
    assert claim.is_strong_assertion is False

    issue = DisagreementIssue(
        issue_id="i-1",
        category=DisagreementCategory.PREMISE_DIFF,
        claim_ids=["c-1"],
        summary="前提不同",
    )
    assert issue.evidence == []
    assert issue.category is DisagreementCategory.PREMISE_DIFF


# ---------------------------------------------------------------------------
# Decision draft / state machine
# ---------------------------------------------------------------------------


def test_decision_draft_defaults():
    draft = make_draft()
    assert draft.status is AuditStatus.CREATED
    assert draft.opinion_advisor_ids == []
    assert draft.issues == []
    assert draft.machine_verdict == "DRAFT"
    assert draft.human_approver is None


def test_full_legal_transition_chain_with_approver():
    draft = make_draft()
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    assert draft.status is AuditStatus.INDEPENDENT_DONE

    draft.transition_to(AuditStatus.COMPARED)
    assert draft.status is AuditStatus.COMPARED

    draft.transition_to(AuditStatus.NEEDS_VERIFICATION)
    assert draft.status is AuditStatus.NEEDS_VERIFICATION

    draft.transition_to(AuditStatus.READY_FOR_REVIEW)
    assert draft.status is AuditStatus.READY_FOR_REVIEW

    draft.transition_to(
        AuditStatus.APPROVED, human_approver="alice"
    )
    assert draft.status is AuditStatus.APPROVED
    assert draft.human_approver == "alice"
    assert draft.machine_verdict == "DRAFT"


def test_comparison_can_go_directly_to_review_and_be_rejected():
    draft = make_draft()
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    draft.transition_to(AuditStatus.COMPARED)
    draft.transition_to(AuditStatus.READY_FOR_REVIEW)
    draft.transition_to(AuditStatus.REJECTED, human_approver="bob")
    assert draft.status is AuditStatus.REJECTED
    assert draft.human_approver == "bob"


def test_skip_transition_is_blocked():
    draft = make_draft()
    with pytest.raises(IllegalTransitionError):
        draft.transition_to(AuditStatus.APPROVED, human_approver="alice")
    assert draft.status is AuditStatus.CREATED


def test_same_status_transition_is_blocked():
    draft = make_draft()
    with pytest.raises(IllegalTransitionError):
        draft.transition_to(AuditStatus.CREATED)
    assert draft.status is AuditStatus.CREATED


def test_backwards_transition_is_blocked():
    draft = make_draft()
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    with pytest.raises(IllegalTransitionError):
        draft.transition_to(AuditStatus.CREATED)
    assert draft.status is AuditStatus.INDEPENDENT_DONE


@pytest.mark.parametrize("approver", [None, "", "   "])
def test_approval_requires_non_empty_human_approver(approver):
    draft = make_draft()
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    draft.transition_to(AuditStatus.COMPARED)
    draft.transition_to(AuditStatus.READY_FOR_REVIEW)

    with pytest.raises(IllegalTransitionError):
        draft.transition_to(AuditStatus.APPROVED, human_approver=approver)

    assert draft.status is AuditStatus.READY_FOR_REVIEW
    assert draft.human_approver is None


@pytest.mark.parametrize("approver", [None, "", "   "])
def test_rejection_requires_non_empty_human_approver(approver):
    draft = make_draft()
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    draft.transition_to(AuditStatus.COMPARED)
    draft.transition_to(AuditStatus.READY_FOR_REVIEW)

    with pytest.raises(IllegalTransitionError):
        draft.transition_to(AuditStatus.REJECTED, human_approver=approver)

    assert draft.status is AuditStatus.READY_FOR_REVIEW
    assert draft.human_approver is None


def test_terminal_states_cannot_transition_again():
    draft = make_draft()
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    draft.transition_to(AuditStatus.COMPARED)
    draft.transition_to(AuditStatus.READY_FOR_REVIEW)
    draft.transition_to(AuditStatus.APPROVED, human_approver="alice")

    for target in AuditStatus:
        with pytest.raises(IllegalTransitionError):
            draft.transition_to(target, human_approver="alice")


def test_direct_status_assignment_is_blocked():
    draft = make_draft()
    with pytest.raises(IllegalTransitionError):
        draft.status = AuditStatus.APPROVED
    with pytest.raises(IllegalTransitionError):
        draft.status = AuditStatus.CREATED
    assert draft.status is AuditStatus.CREATED


def test_machine_verdict_cannot_be_final():
    with pytest.raises(ValidationError):
        DecisionDraft(
            run_id="run-001",
            question="q",
            machine_verdict="FINAL",
        )

    draft = make_draft()
    with pytest.raises(ValidationError):
        draft.machine_verdict = "FINAL"
    assert draft.machine_verdict == "DRAFT"


def test_unknown_transition_target_is_illegal():
    draft = make_draft()
    with pytest.raises(IllegalTransitionError):
        draft.transition_to("NOT_A_STATUS")


# ---------------------------------------------------------------------------
# SourceRef serialization contract
# ---------------------------------------------------------------------------


def test_sourceref_serializes_exactly_six_contract_fields():
    ref = SourceRef(**make_source_ref())
    dumped = ref.model_dump(mode="json")
    assert set(dumped) == {
        "vault_id",
        "relative_path",
        "heading_path",
        "line_start",
        "line_end",
        "content_sha256",
    }
    assert isinstance(dumped["line_start"], int)
    assert isinstance(dumped["line_end"], int)
    assert isinstance(dumped["heading_path"], list)


def test_sourceref_validate_roundtrip_is_equal():
    ref = SourceRef(**make_source_ref())
    restored = SourceRef.model_validate(ref.model_dump(mode="json"))
    assert restored == ref
    assert restored.model_dump() == ref.model_dump()


def test_sourceref_json_roundtrip_keeps_all_fields():
    ref = SourceRef(**make_source_ref(heading_path=[], line_start=1, line_end=3))
    payload = json.dumps(ref.model_dump(mode="json"))
    loaded = json.loads(payload)
    assert set(loaded) == set(ref.model_dump(mode="json"))
    restored = SourceRef.model_validate(loaded)
    assert restored == ref


def test_sourceref_is_frozen():
    ref = SourceRef(**make_source_ref())
    with pytest.raises(ValidationError):
        ref.line_start = 1
