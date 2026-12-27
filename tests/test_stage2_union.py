"""Tests for the dual-channel union view (card A-07)."""

from __future__ import annotations

import pytest

from cross_audit.schema import (
    ClaimItem,
    DisagreementCategory,
    DisagreementIssue,
)
from cross_audit.stage2_compare import (
    ComparisonResult,
    FactCheckItem,
    FactCheckKind,
)
from cross_audit.stage2_union import merge_comparisons


def _result(
    *,
    issues: list[DisagreementIssue],
    queue: list[FactCheckItem] | None = None,
    early_stop: bool = False,
    claims: list[ClaimItem] | None = None,
) -> ComparisonResult:
    return ComparisonResult(
        question="q?",
        alias_map={"gpt": "Advisor-Alpha", "gemini": "Advisor-Beta"},
        claims=claims
        or [
            ClaimItem(
                claim_id="alpha-1",
                advisor_id="gpt",
                text="样例系统的 Q7 跑分是 18/18 已满分通过",
            ),
            ClaimItem(
                claim_id="beta-1",
                advisor_id="gemini",
                text="样例系统的 Q7 跑分只有 14/18 还没满分",
            ),
        ],
        issues=issues,
        core_issue_ids=[i.issue_id for i in issues],
        fact_check_queue=queue or [],
        early_stop=early_stop,
        early_stop_reason="test",
    )


def _issue(
    issue_id: str, category: DisagreementCategory, summary: str
) -> DisagreementIssue:
    return DisagreementIssue(
        issue_id=issue_id,
        category=category,
        claim_ids=["alpha-1", "beta-1"],
        summary=summary,
    )


def test_merge_namespaces_ids_and_keeps_provenance() -> None:
    left = _result(issues=[_issue("issue-1", DisagreementCategory.CONSENSUS, "一致")])
    right = _result(issues=[_issue("issue-1", DisagreementCategory.CONSENSUS, "一致")])
    union = merge_comparisons({"codex": left, "opencode": right})
    assert union.channels == ["codex", "opencode"]
    assert {i.issue.issue_id for i in union.issues} == {
        "codex:issue-1",
        "opencode:issue-1",
    }
    assert {c.claim.claim_id for c in union.claims} == {
        "codex:alpha-1",
        "codex:beta-1",
        "opencode:alpha-1",
        "opencode:beta-1",
    }
    # Same category on the same topic is not a conflict.
    assert union.topic_conflicts == []


def test_topic_conflict_adjudicates_to_most_cautious() -> None:
    left = _result(
        issues=[
            _issue(
                "issue-1",
                DisagreementCategory.CONSENSUS,
                "Q7 跑分 18/18 双方一致认为已经满分",
            )
        ]
    )
    right = _result(
        issues=[
            _issue(
                "issue-1",
                DisagreementCategory.NEEDS_VERIFICATION,
                "Q7 跑分 18/18 与 14/18 数字冲突需要核实",
            )
        ]
    )
    union = merge_comparisons({"codex": left, "opencode": right})
    assert len(union.topic_conflicts) == 1
    conflict = union.topic_conflicts[0]
    assert conflict.adjudicated_category == (
        DisagreementCategory.NEEDS_VERIFICATION
    )
    assert {
        conflict.left_category,
        conflict.right_category,
    } == {
        DisagreementCategory.CONSENSUS,
        DisagreementCategory.NEEDS_VERIFICATION,
    }


def test_fact_check_queue_dedupes_same_assertion() -> None:
    item = FactCheckItem(
        item_id="fc-1",
        kind=FactCheckKind.CONTRADICTORY_NUMBERS,
        claim_ids=["alpha-1", "beta-1"],
        detail="数字冲突",
    )
    left = _result(issues=[], queue=[item])
    right = _result(issues=[], queue=[item.model_copy()])
    union = merge_comparisons({"codex": left, "opencode": right})
    assert len(union.fact_check_queue) == 1
    assert union.fact_check_queue[0].channels == ["codex", "opencode"]


def test_fact_check_queue_keeps_distinct_items() -> None:
    left = _result(
        issues=[],
        queue=[
            FactCheckItem(
                item_id="fc-1",
                kind=FactCheckKind.CONTRADICTORY_NUMBERS,
                claim_ids=["alpha-1"],
                detail="甲",
            )
        ],
    )
    right = _result(
        issues=[],
        queue=[
            FactCheckItem(
                item_id="fc-1",
                kind=FactCheckKind.STRONG_ASSERTION_NO_EVIDENCE,
                claim_ids=["beta-1"],
                detail="乙",
            )
        ],
    )
    union = merge_comparisons({"codex": left, "opencode": right})
    assert len(union.fact_check_queue) == 2


def test_union_early_stop_needs_all_channels_and_no_conflict() -> None:
    agree = _issue(
        "issue-1", DisagreementCategory.CONSENSUS, "双方结论一致"
    )
    both_stop = merge_comparisons(
        {
            "codex": _result(issues=[agree], early_stop=True),
            "opencode": _result(issues=[agree], early_stop=True),
        }
    )
    assert both_stop.early_stop is True

    one_stop = merge_comparisons(
        {
            "codex": _result(issues=[agree], early_stop=True),
            "opencode": _result(issues=[agree], early_stop=False),
        }
    )
    assert one_stop.early_stop is False

    conflicted = merge_comparisons(
        {
            "codex": _result(
                issues=[
                    _issue(
                        "issue-1",
                        DisagreementCategory.CONSENSUS,
                        "Q7 跑分 18/18 双方一致认为已经满分",
                    )
                ],
                early_stop=True,
            ),
            "opencode": _result(
                issues=[
                    _issue(
                        "issue-1",
                        DisagreementCategory.PREMISE_DIFF,
                        "Q7 跑分 18/18 的前提不同一方实测一方转述",
                    )
                ],
                early_stop=True,
            ),
        }
    )
    assert conflicted.early_stop is False
    assert len(conflicted.topic_conflicts) == 1
    assert conflicted.topic_conflicts[0].adjudicated_category == (
        DisagreementCategory.PREMISE_DIFF
    )


def test_merge_rejects_empty_and_mismatched_questions() -> None:
    with pytest.raises(ValueError, match="at least one channel"):
        merge_comparisons({})
    left = _result(issues=[])
    right = _result(issues=[]).model_copy(update={"question": "other?"})
    with pytest.raises(ValueError, match="different questions"):
        merge_comparisons({"codex": left, "opencode": right})
