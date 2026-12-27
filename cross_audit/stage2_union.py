"""Dual-channel union view of Stage 2 results (card A-07).

A-06 showed the two comparator channels fail in complementary ways:
the OpenCode/DeepSeek-eco channel recalls factual conflicts well but
once swallowed a false consensus; the Codex channel never produced a
false consensus but relabels factual disputes as premise/route
differences.  A-07 therefore runs the *same* final prompt through
both channels and presents Stage 3 with the union:

- every claim / issue / fact-check item keeps its channel provenance
  (ids are namespaced ``<channel>:<original id>``);
- the fact-check queue is the union of both channels' queues,
  de-duplicated on (kind, the set of referenced claim *texts*) —
  the same assertion extracted twice is queued once;
- **topic conflicts**: when the two channels place on-topic issues
  with *different* categories on the same gold-style topic, the pair
  is surfaced explicitly and adjudicated by a fixed precedence —
  ``NEEDS_VERIFICATION > PREMISE_DIFF > ROUTE_TRADE_OFF >
  CONSENSUS`` — the most cautious reading wins, because a missed
  verification or a manufactured consensus is costlier than an extra
  check.  The adjudication is a display rule for the human, not a
  verdict: both original issues stay in the union untouched;
- **union early stop** fires only when *every* channel early-stops
  and no topic conflict adjudicates away from ``CONSENSUS``.

The cost of the union is stated, not hidden: issue counts add up
across channels (the same topic may appear twice, once per channel),
recall measured on the union is an upper bound on what either single
channel achieves, and conflicting categories on one topic are a
deliberate output — Stage 3 exists to rule on them.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from .schema import ClaimItem, DisagreementCategory, DisagreementIssue
from .stage2_compare import ComparisonResult, FactCheckItem, TopicConflict
from .stage2_eval import _best_similarity
from .eval_loader import GoldLabel

#: Most-cautious-first adjudication precedence for topic conflicts.
_PRECEDENCE: dict[DisagreementCategory, int] = {
    DisagreementCategory.NEEDS_VERIFICATION: 0,
    DisagreementCategory.PREMISE_DIFF: 1,
    DisagreementCategory.ROUTE_TRADE_OFF: 2,
    DisagreementCategory.CONSENSUS: 3,
}


class UnionClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: str
    claim: ClaimItem


class UnionIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: str
    issue: DisagreementIssue


class UnionFactCheckItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channels: list[str] = Field(min_length=1)
    item: FactCheckItem


class UnionComparison(BaseModel):
    """The merged dual-channel view handed to Stage 3."""

    model_config = ConfigDict(extra="forbid")

    question: str
    channels: list[str] = Field(min_length=1)
    claims: list[UnionClaim] = Field(default_factory=list)
    issues: list[UnionIssue] = Field(default_factory=list)
    fact_check_queue: list[UnionFactCheckItem] = Field(default_factory=list)
    topic_conflicts: list[TopicConflict] = Field(default_factory=list)
    early_stop: bool = False
    early_stop_reason: str = ""


def _topic_text(
    issue: DisagreementIssue, claim_texts: dict[str, str]
) -> str:
    parts = [issue.summary]
    parts += [
        claim_texts[cid] for cid in issue.claim_ids if cid in claim_texts
    ]
    return "\n".join(parts)


def _same_topic(
    left: DisagreementIssue,
    left_claims: dict[str, str],
    right: DisagreementIssue,
    right_claims: dict[str, str],
) -> bool:
    """On-topic test for cross-channel conflict detection.

    Require bigram overlap as well as common tokens for short topics.
    Shared tokens alone often reflect the common input, not agreement.
    """

    probe = GoldLabel(
        issue_id="probe",
        category=left.category,
        summary=left.summary,
        gpt_position=_topic_text(left, left_claims),
    )
    jaccard, shared = _best_similarity(probe, right, right_claims)
    return (jaccard >= 0.10 and shared >= 2) or jaccard >= 0.20


def merge_comparisons(
    results: dict[str, ComparisonResult],
) -> UnionComparison:
    """Merge per-channel Stage 2 results into the union view."""

    if not results:
        raise ValueError("merge_comparisons needs at least one channel")
    channels = sorted(results)
    questions = {r.question for r in results.values()}
    if len(questions) != 1:
        raise ValueError(
            f"channels compared different questions: {sorted(questions)}"
        )

    claims: list[UnionClaim] = []
    issues: list[UnionIssue] = []
    claim_texts_by_channel: dict[str, dict[str, str]] = {}
    for channel in channels:
        result = results[channel]
        claim_texts_by_channel[channel] = {
            c.claim_id: c.text for c in result.claims
        }
        claims += [
            UnionClaim(channel=channel, claim=c) for c in result.claims
        ]
        issues += [
            UnionIssue(channel=channel, issue=i) for i in result.issues
        ]

    # Fact-check union, de-duplicated on (kind, referenced claim texts).
    merged_queue: list[UnionFactCheckItem] = []
    by_key: dict[tuple, UnionFactCheckItem] = {}
    for channel in channels:
        result = results[channel]
        texts = claim_texts_by_channel[channel]
        for item in result.fact_check_queue:
            key = (
                item.kind,
                tuple(
                    sorted(
                        re.sub(r"\s+", " ", texts.get(cid, cid)).strip()
                        for cid in item.claim_ids
                    )
                ),
            )
            if key in by_key:
                existing = by_key[key]
                if channel not in existing.channels:
                    existing.channels.append(channel)
            else:
                entry = UnionFactCheckItem(
                    channels=[channel],
                    item=item.model_copy(
                        update={
                            "item_id": f"{channel}:{item.item_id}",
                            "claim_ids": [
                                f"{channel}:{cid}"
                                for cid in item.claim_ids
                            ],
                        }
                    ),
                )
                by_key[key] = entry
                merged_queue.append(entry)

    # Cross-channel topic conflicts (only meaningful with 2 channels,
    # but written pairwise so a third channel degrades gracefully).
    conflicts: list[TopicConflict] = []
    for li, left_channel in enumerate(channels):
        for right_channel in channels[li + 1 :]:
            left_result = results[left_channel]
            right_result = results[right_channel]
            for left_issue in left_result.issues:
                for right_issue in right_result.issues:
                    if left_issue.category == right_issue.category:
                        continue
                    if not _same_topic(
                        left_issue,
                        claim_texts_by_channel[left_channel],
                        right_issue,
                        claim_texts_by_channel[right_channel],
                    ):
                        continue
                    adjudicated = min(
                        (left_issue.category, right_issue.category),
                        key=lambda c: _PRECEDENCE[c],
                    )
                    conflicts.append(
                        TopicConflict(
                            left_channel=left_channel,
                            left_issue_id=left_issue.issue_id,
                            left_category=left_issue.category,
                            right_channel=right_channel,
                            right_issue_id=right_issue.issue_id,
                            right_category=right_issue.category,
                            adjudicated_category=adjudicated,
                        )
                    )

    early_stop = all(results[c].early_stop for c in channels)
    if early_stop and any(
        c.adjudicated_category != DisagreementCategory.CONSENSUS
        for c in conflicts
    ):
        early_stop = False
        reason = (
            "a topic conflict adjudicates away from CONSENSUS; "
            "the union does not early-stop"
        )
    elif early_stop:
        reason = "every channel early-stopped and no topic conflict"
    else:
        stopped = [c for c in channels if results[c].early_stop]
        reason = (
            "not all channels early-stopped "
            f"(early-stopped: {stopped or 'none'})"
        )

    # Namespace claim/issue ids per channel in the merged view.
    merged_claims = [
        UnionClaim(
            channel=uc.channel,
            claim=uc.claim.model_copy(
                update={"claim_id": f"{uc.channel}:{uc.claim.claim_id}"}
            ),
        )
        for uc in claims
    ]
    merged_issues = [
        UnionIssue(
            channel=ui.channel,
            issue=ui.issue.model_copy(
                update={
                    "issue_id": f"{ui.channel}:{ui.issue.issue_id}",
                    "claim_ids": [
                        f"{ui.channel}:{cid}" for cid in ui.issue.claim_ids
                    ],
                }
            ),
        )
        for ui in issues
    ]
    return UnionComparison(
        question=questions.pop(),
        channels=channels,
        claims=merged_claims,
        issues=merged_issues,
        fact_check_queue=merged_queue,
        topic_conflicts=conflicts,
        early_stop=early_stop,
        early_stop_reason=reason,
    )
