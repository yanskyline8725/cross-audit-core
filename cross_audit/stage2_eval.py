"""Stage 2 replay scoring (card A-06) against the A-03 golden dataset.

Scores the issues produced by :mod:`cross_audit.stage2_compare` for a
case against that case's human-annotated gold labels:

- **Category recall**: for each gold label, a predicted issue counts
  as a hit only when it has the *same category* and is *on the same
  topic* (topic similarity over the label summary / positions vs the
  issue's topic text — its summary plus the texts of the claims it
  references, since summaries paraphrase freely while claims stay
  close to the source wording).  Matching is greedy,
  best-similarity first, one predicted issue per gold label.
- **Premise-diff counter-example check**: for every gold
  ``PREMISE_DIFF`` label, prefer an on-topic ``PREMISE_DIFF``
  prediction. If that category has no on-topic prediction and
  ``CONSENSUS`` does, record a *false consensus*.

Topic similarity combines Chinese character-bigram Jaccard with
shared "key tokens" (numbers, ratios and latin identifiers such as
``18/18``, ``Q7``, ``Demo``), which carry most of the topical signal
in these review texts.
"""

from __future__ import annotations

import re
from typing import Iterable

from pydantic import BaseModel, ConfigDict

from .eval_loader import EvalCase, GoldLabel
from .schema import ClaimItem, DisagreementCategory, DisagreementIssue

_NUMBER_RE = re.compile(r"\d+(?:[./:]\d+)*%?")
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")

#: A same-category predicted issue is a hit when its bigram Jaccard
#: with the gold label reaches this, or it shares enough key tokens.
MATCH_JACCARD = 0.10
MATCH_SHARED_KEYS = 2
MATCH_MIXED_JACCARD = 0.03
#: Lower bar for "this predicted issue is about the gold topic at all"
#: (used only by the premise-diff false-consensus check).
TOPIC_JACCARD = 0.05


def key_tokens(text: str) -> set[str]:
    """Numbers/ratios and latin identifiers carrying topical signal."""

    tokens = {m.group(0) for m in _NUMBER_RE.finditer(text)}
    tokens |= {m.group(0).lower() for m in _LATIN_RE.finditer(text)}
    return {t for t in tokens if len(t) >= 2 or t.isdigit()}


def _bigrams(text: str) -> set[str]:
    grams: set[str] = set()
    for run in _CJK_RE.findall(text):
        grams |= {run[i : i + 2] for i in range(len(run) - 1)}
    return grams


def topic_similarity(a: str, b: str) -> tuple[float, int]:
    """Return ``(bigram_jaccard, shared_key_token_count)`` for a/b."""

    ga, gb = _bigrams(a), _bigrams(b)
    union = ga | gb
    jaccard = len(ga & gb) / len(union) if union else 0.0
    shared = len(key_tokens(a) & key_tokens(b))
    return jaccard, shared


def _is_match(jaccard: float, shared_keys: int) -> bool:
    return (
        jaccard >= MATCH_JACCARD
        or shared_keys >= MATCH_SHARED_KEYS
        or (shared_keys >= 1 and jaccard >= MATCH_MIXED_JACCARD)
    )


def _label_topic_texts(label: GoldLabel) -> list[str]:
    texts = [label.summary]
    if label.gpt_position:
        texts.append(label.gpt_position)
    if label.gemini_position:
        texts.append(label.gemini_position)
    return texts


def _issue_topic_text(
    issue: DisagreementIssue, claim_texts: dict[str, str]
) -> str:
    """An issue's topic: its summary plus its referenced claims' texts.

    The comparator's summaries paraphrase freely (model-dependent
    vocabulary), while the extracted claims stay close to the source
    wording; the scored unit is the issue *with* its claims.
    """

    parts = [issue.summary]
    parts += [
        claim_texts[cid] for cid in issue.claim_ids if cid in claim_texts
    ]
    return "\n".join(parts)


def _best_similarity(
    label: GoldLabel,
    issue: DisagreementIssue,
    claim_texts: dict[str, str],
) -> tuple[float, int]:
    topic = _issue_topic_text(issue, claim_texts)
    best = (0.0, 0)
    for text in _label_topic_texts(label):
        sim = topic_similarity(text, topic)
        if sim[0] + sim[1] * 0.01 > best[0] + best[1] * 0.01:
            best = sim
    return best


class LabelOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    issue_id: str
    category: DisagreementCategory
    matched: bool
    matched_issue_id: str | None = None
    jaccard: float = 0.0
    shared_keys: int = 0


class PremiseDiffOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    issue_id: str
    best_issue_id: str | None = None
    best_category: DisagreementCategory | None = None
    jaccard: float = 0.0
    shared_keys: int = 0
    false_consensus: bool = False


class CaseScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    outcomes: tuple[LabelOutcome, ...] = ()
    premise_diff: tuple[PremiseDiffOutcome, ...] = ()

    def recall(self, category: DisagreementCategory) -> tuple[int, int]:
        """``(hits, total)`` for one category in this case."""

        selected = [o for o in self.outcomes if o.category == category]
        return sum(1 for o in selected if o.matched), len(selected)


def score_case(
    case: EvalCase,
    predicted: Iterable[DisagreementIssue],
    claims: Iterable[ClaimItem] = (),
) -> CaseScore:
    """Score predicted issues against one case's gold labels."""

    predicted = list(predicted)
    claim_texts = {c.claim_id: c.text for c in claims}
    pairs: list[tuple[float, int, int, int]] = []
    for gi, label in enumerate(case.labels):
        for pi, issue in enumerate(predicted):
            if issue.category != label.category:
                continue
            jaccard, shared = _best_similarity(label, issue, claim_texts)
            if _is_match(jaccard, shared):
                pairs.append((jaccard + shared * 0.01, gi, pi, shared))
    pairs.sort(reverse=True)
    used_gold: set[int] = set()
    used_pred: set[int] = set()
    matched: dict[int, tuple[str, float, int]] = {}
    for score, gi, pi, shared in pairs:
        if gi in used_gold or pi in used_pred:
            continue
        used_gold.add(gi)
        used_pred.add(pi)
        label = case.labels[gi]
        jaccard, _ = _best_similarity(label, predicted[pi], claim_texts)
        matched[gi] = (predicted[pi].issue_id, jaccard, shared)
    outcomes = []
    for gi, label in enumerate(case.labels):
        if gi in matched:
            issue_id, jaccard, shared = matched[gi]
            outcomes.append(
                LabelOutcome(
                    issue_id=label.issue_id,
                    category=label.category,
                    matched=True,
                    matched_issue_id=issue_id,
                    jaccard=round(jaccard, 4),
                    shared_keys=shared,
                )
            )
        else:
            outcomes.append(
                LabelOutcome(
                    issue_id=label.issue_id,
                    category=label.category,
                    matched=False,
                )
            )

    premise: list[PremiseDiffOutcome] = []
    for label in case.labels:
        if label.category != DisagreementCategory.PREMISE_DIFF:
            continue
        best_issue: DisagreementIssue | None = None
        best_sim = (0.0, 0)
        best_rank = (False, 0.0)
        for category in (DisagreementCategory.PREMISE_DIFF, DisagreementCategory.CONSENSUS):
            for issue in predicted:
                if issue.category != category:
                    continue
                jaccard, shared = _best_similarity(label, issue, claim_texts)
                on_topic = _is_match(jaccard, shared) or jaccard >= TOPIC_JACCARD
                rank = (on_topic, jaccard + shared * 0.01)
                if rank > best_rank:
                    best_rank = rank
                    best_sim = (jaccard, shared)
                    best_issue = issue
            if best_rank[0]:
                break
        premise.append(
            PremiseDiffOutcome(
                issue_id=label.issue_id,
                best_issue_id=best_issue.issue_id if best_issue else None,
                best_category=best_issue.category if best_issue else None,
                jaccard=round(best_sim[0], 4),
                shared_keys=best_sim[1],
                false_consensus=bool(
                    best_rank[0]
                    and best_issue is not None
                    and best_issue.category
                    == DisagreementCategory.CONSENSUS
                ),
            )
        )
    return CaseScore(
        case_id=case.case_id,
        outcomes=tuple(outcomes),
        premise_diff=tuple(premise),
    )
