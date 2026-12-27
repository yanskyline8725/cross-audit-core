"""Stage 2 (card A-06): anonymized claim extraction + four-way alignment.

Takes the two independent :class:`ModelOpinion` answers of a run and
produces the aligned comparison that Stage 3 (human ruling) consumes:

- **Anonymization**: the opinions are presented to the comparator model
  only as ``Advisor-Alpha`` / ``Advisor-Beta`` (aliases assigned
  deterministically by sorted ``advisor_id``).  Occurrences of the real
  ``advisor_id`` / ``model_label`` inside the answer text are scrubbed
  to the alias, so the comparator cannot favour a known model.  The
  alias map is kept in the result and claim ownership is de-anonymized
  on the way out.
- **Anti-sycophancy adversarial instruction**: the comparator prompt
  explicitly forbids manufacturing consensus — superficial agreement
  reached from *different premises* must be classified
  ``PREMISE_DIFF``, never ``CONSENSUS``; certainty without evidence
  must be flagged, not smoothed over.
- **Extraction + alignment**: one comparator call (default:
  :class:`OpenCodeAdapter`, the A-05 controlled channel) extracts both
  sides' concrete claims and aligns them into the four
  :class:`DisagreementCategory` classes of the A-01 schema.
- **Fact-Check Queue**: strong assertions without evidence and
  mutually contradictory numbers are queued for verification.  A
  deterministic code-side backstop re-queues any extracted claim the
  model marked as a strong assertion without evidence but forgot to
  queue; the model can add items, it cannot silently drop them.
- **High-consensus early stop**: decided by deterministic code, never
  by the model — early stop fires only when at least one core issue
  exists, every core issue is ``CONSENSUS``, no issue is
  ``NEEDS_VERIFICATION`` and the Fact-Check Queue is empty.  When it
  fires, the run may skip the second-round follow-up questions.

Failure discipline matches A-05: malformed comparator output raises
:class:`Stage2Error` and produces *no* partial result.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import time
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Callable, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .adapters.cli_adapter import CliAdapterError, CliRunRecord, OpenCodeAdapter
from .schema import (
    AuditInput,
    AuditStatus,
    ClaimItem,
    DecisionDraft,
    DisagreementCategory,
    DisagreementIssue,
    ModelOpinion,
    PclPremise,
    SourceRef,
    SourceRefV2,
)

ALPHA = "Advisor-Alpha"
BETA = "Advisor-Beta"

#: Explicit claim ids the comparator must declare: "Alpha-<n>" /
#: "Beta-<n>" with a positive integer suffix (card-2 discipline).
_CLAIM_ID_RE = re.compile(r"^(Alpha|Beta)-([1-9][0-9]*)$")

#: Categories that block an early stop when they appear on a core issue.
_CORE_BLOCKING = frozenset(
    {DisagreementCategory.PREMISE_DIFF, DisagreementCategory.ROUTE_TRADE_OFF}
)


class Stage2Error(Exception):
    """Stage 2 failed; no comparison result was produced."""


class ClaimReferenceError(Stage2Error):
    """Comparator output failed claim-id validation.

    Raised when a claim carries a missing/malformed id, an id whose
    side prefix disagrees with the claim's side, a duplicate id, or
    when an issue / fact-check entry references an undeclared id.
    This is the one repairable failure class: compare_opinions may
    re-ask once with the precise error (card-2 discipline); every
    other Stage2Error is final for the attempt.
    """


class FactCheckKind(str, Enum):
    STRONG_ASSERTION_NO_EVIDENCE = "STRONG_ASSERTION_NO_EVIDENCE"
    CONTRADICTORY_NUMBERS = "CONTRADICTORY_NUMBERS"


class FactCheckItem(BaseModel):
    """One entry of the Fact-Check Queue."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    kind: FactCheckKind
    claim_ids: list[str] = Field(min_length=1)
    detail: str = Field(min_length=1)


class TopicConflict(BaseModel):
    """Two channels disagree on the category of the same topic."""

    model_config = ConfigDict(extra="forbid")

    left_channel: str
    left_issue_id: str
    left_category: DisagreementCategory
    right_channel: str
    right_issue_id: str
    right_category: DisagreementCategory
    adjudicated_category: DisagreementCategory


def topic_conflict_key(conflict: TopicConflict) -> str:
    return f"{conflict.left_channel}:{conflict.left_issue_id}|{conflict.right_channel}:{conflict.right_issue_id}"


class DissentOriginal(BaseModel):
    """Exact archived answer from an advisor linked to a disputed issue."""

    model_config = ConfigDict(extra="forbid")

    advisor_id: str
    raw_markdown: str
    content_sha256: str


class ComparisonResult(BaseModel):
    """Full Stage 2 output for one pair of opinions (always a draft)."""

    model_config = ConfigDict(extra="forbid")

    question: str
    alias_map: dict[str, str]  # real advisor_id -> anonymized alias
    claims: list[ClaimItem] = Field(default_factory=list)
    issues: list[DisagreementIssue] = Field(default_factory=list)
    core_issue_ids: list[str] = Field(default_factory=list)
    fact_check_queue: list[FactCheckItem] = Field(default_factory=list)
    topic_conflicts: list[TopicConflict] = Field(default_factory=list)
    early_stop: bool = False
    early_stop_reason: str = ""
    missing_evidence_claim_ids: list[str] = Field(default_factory=list)
    # None identifies Stage 2 artifacts written before versioned export.
    pcl_premises: list[PclPremise] | None = None
    no_pcl_premises: bool = False
    dissent_originals: list[DissentOriginal] = Field(default_factory=list)

    def approval_evidence_ref(self) -> str:
        body = self.model_dump(
            mode="json",
            include={
                "question", "claims", "issues", "core_issue_ids",
                "pcl_premises", "dissent_originals",
            },
        )
        # Older comparisons did not carry either of these fields.
        if self.no_pcl_premises:
            body["no_pcl_premises"] = self.no_pcl_premises
        if body["pcl_premises"] is not None:
            for premise in body["pcl_premises"]:
                if premise["content_sha256"] is None:
                    del premise["content_sha256"]
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return "evidence_sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def require_evidence(self) -> None:
        missing = [claim.claim_id for claim in self.claims if not claim.evidence]
        if missing or not self.claims or any(not issue.evidence for issue in self.issues):
            raise Stage2Error(f"missing SourceRef evidence (claims: {missing})")
        if any(
            not isinstance(ref, SourceRefV2) or ref.trust is None
            for entry in [*self.claims, *self.issues] for ref in entry.evidence
        ):
            raise Stage2Error("approved evidence must use SourceRef v2 with declared trust")
        if self.no_pcl_premises:
            if self.pcl_premises != []:
                raise Stage2Error("no-PCL-premises declaration requires an empty premise list")
        elif not self.pcl_premises or any(p.content_sha256 is None for p in self.pcl_premises):
            raise Stage2Error("v2 approval requires content-bound PCL premises or --no-pcl-premises")


class CompareExtractor(Protocol):
    """Anything that turns a comparator prompt into raw output text."""

    def __call__(self, prompt: str) -> str: ...


# ---------------------------------------------------------------------------
# Anonymization
# ---------------------------------------------------------------------------


def _scrub(text: str, needle: str, alias: str) -> str:
    """Replace *needle* with *alias* outside latin word characters.

    Word boundaries (``\\b``) do not fire between CJK characters, so
    the guard is an explicit lookaround on ``[A-Za-z0-9]`` only: it
    still protects latin words that merely contain the needle (e.g.
    ``ChatGPT`` keeps its spelling when scrubbing ``gpt``).
    """

    if not needle:
        return text
    pattern = rf"(?<![A-Za-z0-9]){re.escape(needle)}(?![A-Za-z0-9])"
    return re.sub(pattern, alias, text, flags=re.IGNORECASE)


def anonymize_opinions(
    opinions: list[ModelOpinion],
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Assign Alpha/Beta aliases and scrub identity strings.

    Returns ``(alias_map, [(alias, scrubbed_text), ...])`` with the
    pairs in alias order (Alpha first).  Alias assignment is
    deterministic: sorted by ``advisor_id``.  Every opinion's text is
    scrubbed for *both* advisors' identity strings (each replaced by
    its own alias), so cross-references cannot leak identities either.
    """

    if len(opinions) != 2:
        raise Stage2Error(
            f"stage 2 compares exactly two opinions, got {len(opinions)}"
        )
    ordered = sorted(opinions, key=lambda op: op.advisor_id)
    if ordered[0].advisor_id == ordered[1].advisor_id:
        raise Stage2Error(
            f"duplicate advisor_id: {ordered[0].advisor_id!r}"
        )
    aliases = [ALPHA, BETA]
    alias_map: dict[str, str] = {
        opinion.advisor_id: alias
        for opinion, alias in zip(ordered, aliases)
    }
    needles = sorted(
        (
            (needle, alias_map[opinion.advisor_id])
            for opinion in ordered
            for needle in (opinion.advisor_id, opinion.model_label)
            if needle
        ),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    pairs: list[tuple[str, str]] = []
    for opinion, alias in zip(ordered, aliases):
        text = opinion.raw_markdown
        for needle, replacement in needles:
            text = _scrub(text, needle, replacement)
        pairs.append((alias, text))
    return alias_map, pairs


# ---------------------------------------------------------------------------
# Comparator prompt (with the anti-sycophancy adversarial instruction)
# ---------------------------------------------------------------------------

_ADVERSARIAL_INSTRUCTION = """\
You are the comparison analyst of a cross-audit panel. You are NOT a
mediator and NOT a summarizer. Your job is to expose exactly where the
two advisors agree, where they only *appear* to agree, and where they
conflict. You must be adversarial about agreement:

1. NEVER manufacture consensus. If both sides reach a similar
   conclusion from DIFFERENT premises, different evidence, different
   definitions or different evaluation criteria, that is PREMISE_DIFF,
   not CONSENSUS. Superficial agreement on different premises is the
   most dangerous output you can produce; hunt for it explicitly.
2. If both sides state the same fact with different numbers, dates or
   quantities, that is a contradiction: classify the issue
   NEEDS_VERIFICATION and add a CONTRADICTORY_NUMBERS entry to the
   fact_check list.
3. A claim stated with certainty but supported by no cited evidence,
   source or derivation is a strong assertion: mark it
   "strong_assertion": true and "has_evidence": false, and add a
   STRONG_ASSERTION_NO_EVIDENCE entry to the fact_check list.
4. If one side asserts X and the other asserts not-X about a checkable
   fact, classify NEEDS_VERIFICATION. If they recommend different
   courses of action for the same goal, classify ROUTE_TRADE_OFF. Do
   not soften either into CONSENSUS.
5. CONSENSUS requires: same conclusion AND same premise AND no
   unresolved factual conflict on that topic.
6. Extract only claims that are actually present in the texts. Do not
   invent claims, do not import outside knowledge, and refer to the
   two sides ONLY as Advisor-Alpha and Advisor-Beta.
7. Mark an issue "core": true when it bears on the central decision of
   the question (the main recommendation, the go/no-go judgement, or a
   fact that verdict depends on); side remarks are "core": false.
8. Diagnose before remedy: two sides can endorse the same remedy
   while disagreeing about the diagnosis — whether the problem exists
   at all, how severe it is, or what causes it. Agreement on the
   remedy with different diagnoses is PREMISE_DIFF, not CONSENSUS.
   For every topic, compare the diagnoses first, the remedies second.
   Boundary: Before assigning PREMISE_DIFF on diagnosis grounds,
   name the disputed proposition: a claim about whether the
   problem exists, how severe it is, or what causes it, which one
   side affirms and the other denies or materially qualifies. If
   you cannot point to such a proposition — if both sides identify
   the same deficiency and differ only in the facets, examples,
   tests, or missing details they cite — the diagnosis is the
   same: assign CONSENSUS. Different diagnoses count only when
   the sides give distinct answers to that proposition for the
   same conclusion or remedy. For the verdict-scope issue, Block V
   still governs where it differs from this rule.
9. Evidence asymmetry is a premise difference: if one side verified
   a claim by direct inspection (read the source, ran the measurement)
   and the other side only inferred it, hedged it, or repeated a
   second-hand summary, their premises differ — classify
   PREMISE_DIFF; if the underlying fact itself stays contested,
   classify NEEDS_VERIFICATION. Never average an inspected fact and
   a guess into "agreement".
   Boundary: reading the same manuscript, or cautious wording
   ("may", "appears to", "suggests"), does not by itself make an
   inspection asymmetry. Two sides who both worked from the same
   draft or the same checked material, and merely phrase the same
   finding with different caution, are not in an inspected-vs-
   inferred split. An inspection asymmetry counts only when, on
   the same decisive proposition, one side actually inspected
   (read the source, ran the measurement) and the other side only
   inferred, guessed, or repeated second-hand material without
   inspecting it. Factual conflicts still route to
   NEEDS_VERIFICATION (rule 12). For the verdict-scope issue,
   Block V still governs where it differs from this rule.
10. Timing and scope are routes: if both sides endorse the same work
    but differ on when it starts, what may happen before a deadline
    or freeze, or how much of it belongs to this phase, that is
    ROUTE_TRADE_OFF, not CONSENSUS.
11. Mandatory self-check before you output: for every issue you are
    about to mark CONSENSUS, write each side's premise into its
    summary as "Alpha premise: ...; Beta premise: ...". If you
    cannot honestly write the same premise for both sides,
    reclassify the issue as PREMISE_DIFF.
12. Factual disputes stay NEEDS_VERIFICATION: if the sides disagree
    about whether a checkable state of affairs holds (a number,
    whether the code does X, whether a test passed, whether a
    pollution/leak exists), classify NEEDS_VERIFICATION — even when
    their premises also differ. PREMISE_DIFF is reserved for cases
    where the underlying facts are agreed but the judgement
    criterion or premise differs. Do not relabel a factual dispute
    as ROUTE_TRADE_OFF merely because the sides also recommend
    different next steps.
13. Prefer fewer, decision-level issues over many fine-grained
    ones: merge observations that bear on the same decision point
    into one issue. A long list of micro-differences is a failed
    alignment. Two carve-outs override merging: (a) the overall
    verdict on the question itself — the bottom-line recommendation
    or rating — is ALWAYS its own issue and must never be merged
    with any supporting subtopic, however closely related; (b)
    observations about different concrete objects (different
    methods, datasets, experiments, components) must not be merged
    into one issue. Every issue must declare its "scope":
    "verdict" for the single overall-verdict issue, "subtopic" for
    every other issue. There is at most one verdict issue.

Scope-isolated decision blocks. The verdict issue and the
subtopic issues are judged under separate blocks below; neither
block's tests may be applied to the other block's issues.

Block V — applies ONLY to the single verdict-scope issue. On top
of rules 1, 5, 8, 9 and 11 above, the verdict issue may be marked
CONSENSUS only if ALL THREE of the following hold; if any one
fails, classify the verdict issue as PREMISE_DIFF:
  (1) Same overall direction (both accept / both reject / same
      rating side) with no substantial gap in strength or
      strictness — e.g. one side strongly endorsing or scoring
      high while the other only marginally accepts or sits on the
      pass/fail boundary is a threshold difference, not consensus.
  (2) The core positive reasons driving the verdict AND the core
      deduction (score-lowering) reasons are substantially of the
      same kind on both sides. The same rating reached from
      different core reasons is PREMISE_DIFF, however close the
      numbers are.
  (3) No one-sided decisive reservation: neither side rests its
      verdict on a defect it treats as decisive for lowering or
      vetoing the overall judgement while the other side does not
      share that defect or treats it as a minor detail.
Where this block and the general rules differ for the verdict
issue, this block governs.

Block S — applies ONLY to subtopic-scope issues. Subtopic issues
are classified by rules 1-12 exactly as written above, with no
additional gate. The Block V tests must NOT be applied to
subtopic issues: strictness used for the overall verdict must
never cascade into subtopic classification.
"""

_OUTPUT_SPEC = """\
Output format: reply with ONE JSON object and nothing else (no
markdown fences, no commentary). Schema:

{
  "claims": [
    {"id": "Alpha-1", "side": "Alpha" | "Beta",
     "text": "<the claim, in the language of the opinions>",
     "strong_assertion": true | false,
     "has_evidence": true | false{source_field}}
  ],
  "issues": [
    {"category": "CONSENSUS" | "PREMISE_DIFF" | "ROUTE_TRADE_OFF" |
     "NEEDS_VERIFICATION", "core": true | false,
     "scope": "verdict" | "subtopic",
     "summary": "<one or two sentences, in the language of the opinions>",
     "claim_refs": ["Alpha-1", "Beta-2"]}
  ],
  "fact_check": [
    {"kind": "STRONG_ASSERTION_NO_EVIDENCE" | "CONTRADICTORY_NUMBERS",
     "claim_refs": ["Alpha-1"], "detail": "<what must be verified>"}
  ]
}

Claim ids: every claim MUST carry an explicit "id" — "Alpha-<n>"
for Advisor-Alpha's claims, "Beta-<n>" for Advisor-Beta's — numbered
1, 2, 3, ... per side in the order you list them, and the id's side
prefix must match the claim's "side". Claim references in issues and
fact_check must copy these ids exactly. Referencing an id you did
not declare, declaring the same id twice, or an id whose prefix
disagrees with its claim's side invalidates the whole output. Every
issue must reference at least one claim. Every fact_check entry must
reference at least one claim.

JSON hygiene: use strict JSON string escaping. Inside text values,
never use the ASCII double-quote character; quote terms with 「」
instead. A single unescaped quote invalidates the whole output.
"""


def build_compare_prompt(
    question: str,
    pairs: list[tuple[str, str]],
    *,
    numbered_sources: bool = False,
) -> str:
    """Build the comparator prompt from anonymized opinion pairs."""

    source_field = ',\n     "source_numbers": [1]' if numbered_sources else ""
    parts = [
        _ADVERSARIAL_INSTRUCTION,
        "",
        _OUTPUT_SPEC.replace("{source_field}", source_field),
        "",
    ]
    if numbered_sources:
        parts += [
            'Source numbers: every claim must include "source_numbers", an array of '
            'the numbered bundle sources actually cited as evidence in that opinion. '
            'Use [] when no bundle source supports the claim.',
            "",
        ]
    parts += [
        "----- BEGIN MATERIAL -----",
        "## Question under review",
        "",
        question,
        "",
    ]
    for alias, text in pairs:
        parts += [f"## {alias}", "", text, ""]
    parts.append("----- END MATERIAL -----")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Output parsing + deterministic assembly
# ---------------------------------------------------------------------------


class _RawClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = ""
    side: str
    text: str = Field(min_length=1)
    strong_assertion: bool = False
    has_evidence: bool = True
    source_numbers: list[Annotated[int, Field(strict=True, ge=1)]] = Field(default_factory=list)


class _RawIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: DisagreementCategory
    core: bool = False
    scope: str = "subtopic"
    summary: str = Field(min_length=1)
    claim_refs: list[str] = Field(min_length=1)


class _RawFactCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: FactCheckKind
    claim_refs: list[str] = Field(min_length=1)
    detail: str = Field(min_length=1)


class _RawComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[_RawClaim]
    issues: list[_RawIssue] = Field(default_factory=list)
    fact_check: list[_RawFactCheck] = Field(default_factory=list)


def _extract_json_object(text: str) -> dict:
    """Pull the outermost JSON object out of raw comparator output."""

    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end <= start:
        raise Stage2Error(
            "comparator output contains no JSON object; "
            f"first 200 chars: {text[:200]!r}"
        )
    try:
        data = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError:
        # Eco-channel outputs occasionally carry raw control
        # characters (literal newlines) inside string values, which
        # strict JSON rejects.  Retry leniently: strict=False only
        # relaxes control-character handling and cannot change the
        # meaning of already-valid JSON (A3-3 first-try fix).
        try:
            data = json.loads(stripped[start : end + 1], strict=False)
        except json.JSONDecodeError as exc:
            raise Stage2Error(
                f"comparator output is not valid JSON ({exc}); "
                f"first 200 chars: {text[:200]!r}"
            ) from exc
    if not isinstance(data, dict):
        raise Stage2Error("comparator output JSON is not an object")
    return data


def decide_early_stop(
    issues: list[DisagreementIssue],
    core_issue_ids: list[str],
    fact_check_queue: list[FactCheckItem],
    missing_evidence_claim_ids: list[str] | None = None,
) -> tuple[bool, str]:
    """Deterministic high-consensus early-stop decision."""

    if missing_evidence_claim_ids:
        return False, f"missing SourceRef: {', '.join(missing_evidence_claim_ids)}"
    if any(
        issue.category == DisagreementCategory.NEEDS_VERIFICATION
        for issue in issues
    ):
        return False, "NEEDS_VERIFICATION issues present"
    if fact_check_queue:
        return False, "fact-check queue is not empty"
    core = [i for i in issues if i.issue_id in set(core_issue_ids)]
    if not core:
        return False, "no core issue identified"
    blocking = [
        i.issue_id for i in core if i.category in _CORE_BLOCKING
    ]
    if blocking:
        return False, f"core issues not in consensus: {blocking}"
    if not any(
        i.category == DisagreementCategory.CONSENSUS for i in core
    ):
        return False, "no core CONSENSUS issue"
    return True, (
        "all core issues are CONSENSUS, no NEEDS_VERIFICATION issues "
        "and the fact-check queue is empty"
    )


def parse_comparison(
    raw_text: str,
    *,
    question: str,
    alias_map: dict[str, str],
    context_sources: tuple[SourceRef, ...] | None = None,
) -> ComparisonResult:
    """Validate raw comparator output and assemble the typed result.

    Claim ownership is de-anonymized (``ClaimItem.advisor_id`` carries
    the real advisor id); claim ids keep the alias prefix
    (``alpha-1`` / ``beta-1``) so the audit trail stays readable.
    """

    data = _extract_json_object(raw_text)
    try:
        raw = _RawComparison.model_validate(data)
    except Exception as exc:  # pydantic ValidationError -> uniform error
        raise Stage2Error(f"invalid comparator output: {exc}") from exc

    if not raw.claims:
        raise Stage2Error("comparator returned no claims")

    real_by_alias = {alias: real for real, alias in alias_map.items()}
    alias_by_side = {"Alpha": ALPHA, "Beta": BETA}

    claims: list[ClaimItem] = []
    claim_id_by_ref: dict[str, str] = {}
    for raw_claim in raw.claims:
        if raw_claim.side not in alias_by_side:
            raise Stage2Error(
                f"unknown claim side: {raw_claim.side!r}"
            )
        match = _CLAIM_ID_RE.match(raw_claim.id or "")
        if match is None:
            raise ClaimReferenceError(
                f"claim from {raw_claim.side} carries a missing or "
                f"malformed id {raw_claim.id!r}; every claim must "
                f"declare an explicit id like "
                f"\"{raw_claim.side}-1\""
            )
        if match.group(1) != raw_claim.side:
            raise ClaimReferenceError(
                f"claim id {raw_claim.id!r} disagrees with its "
                f"side {raw_claim.side!r}"
            )
        if raw_claim.id in claim_id_by_ref:
            raise ClaimReferenceError(
                f"duplicate claim id {raw_claim.id!r}"
            )
        claim_id = raw_claim.id.lower()
        claim_id_by_ref[raw_claim.id] = claim_id
        evidence = []
        if context_sources is not None:
            for number in dict.fromkeys(raw_claim.source_numbers):
                if number > len(context_sources):
                    raise Stage2Error(f"claim {claim_id} cited unknown Source {number}")
                if raw_claim.has_evidence:
                    ref = context_sources[number - 1]
                    if isinstance(ref, SourceRefV2) and ref.trust is not None:
                        evidence.append(ref)
        claims.append(
            ClaimItem(
                claim_id=claim_id,
                advisor_id=real_by_alias[alias_by_side[raw_claim.side]],
                text=raw_claim.text,
                evidence=evidence,
                is_strong_assertion=raw_claim.strong_assertion,
            )
        )
    claim_by_id = {c.claim_id: c for c in claims}

    def resolve_refs(refs: list[str], owner: str) -> list[str]:
        resolved = []
        for ref in refs:
            if ref not in claim_id_by_ref:
                raise ClaimReferenceError(
                    f"{owner} references unknown claim {ref!r}; "
                    f"declared claim ids: "
                    f"{sorted(claim_id_by_ref)}"
                )
            resolved.append(claim_id_by_ref[ref])
        return resolved

    issues: list[DisagreementIssue] = []
    core_issue_ids: list[str] = []
    verdict_seen = False
    for idx, raw_issue in enumerate(raw.issues, start=1):
        if raw_issue.scope not in ("verdict", "subtopic"):
            raise Stage2Error(
                f"issue {idx} carries unknown scope "
                f"{raw_issue.scope!r}; expected 'verdict' or 'subtopic'"
            )
        if raw_issue.scope == "verdict":
            if verdict_seen:
                raise Stage2Error(
                    "comparator emitted more than one verdict-scope "
                    "issue; at most one is allowed"
                )
            verdict_seen = True
        issue_id = f"issue-{idx}"
        claim_ids = resolve_refs(raw_issue.claim_refs, f"issue {idx}")
        evidence = []
        for claim_id in claim_ids:
            for ref in claim_by_id[claim_id].evidence:
                if ref not in evidence:
                    evidence.append(ref)
        issues.append(
            DisagreementIssue(
                issue_id=issue_id,
                category=raw_issue.category,
                claim_ids=claim_ids,
                evidence=evidence,
                summary=raw_issue.summary,
                scope=raw_issue.scope,
            )
        )
        if raw_issue.core:
            core_issue_ids.append(issue_id)

    queue: list[FactCheckItem] = []
    queued_claims: set[str] = set()
    for idx, raw_item in enumerate(raw.fact_check, start=1):
        claim_ids = resolve_refs(raw_item.claim_refs, f"fact_check {idx}")
        queue.append(
            FactCheckItem(
                item_id=f"fc-{idx}",
                kind=raw_item.kind,
                claim_ids=claim_ids,
                detail=raw_item.detail,
            )
        )
        if raw_item.kind == FactCheckKind.STRONG_ASSERTION_NO_EVIDENCE:
            queued_claims.update(claim_ids)

    # Deterministic backstop: a claim the model itself marked as a
    # strong assertion without evidence must be queued even if the
    # model forgot the fact_check entry.
    next_id = len(queue) + 1
    for raw_claim in raw.claims:
        claim_id = claim_id_by_ref[raw_claim.id]
        has_evidence = (
            raw_claim.has_evidence if context_sources is None else bool(claim_by_id[claim_id].evidence)
        )
        if (
            raw_claim.strong_assertion
            and not has_evidence
            and claim_id not in queued_claims
        ):
            queue.append(
                FactCheckItem(
                    item_id=f"fc-{next_id}",
                    kind=FactCheckKind.STRONG_ASSERTION_NO_EVIDENCE,
                    claim_ids=[claim_id],
                    detail=(
                        "strong assertion without evidence "
                        "(queued by deterministic backstop): "
                        f"{claim_by_id[claim_id].text}"
                    ),
                )
            )
            queued_claims.add(claim_id)
            next_id += 1

    missing_evidence_claim_ids = (
        [] if context_sources is None else [claim.claim_id for claim in claims if not claim.evidence]
    )
    early_stop, reason = decide_early_stop(
        issues, core_issue_ids, queue, missing_evidence_claim_ids,
    )
    return ComparisonResult(
        question=question,
        alias_map=dict(alias_map),
        claims=claims,
        issues=issues,
        core_issue_ids=core_issue_ids,
        fact_check_queue=queue,
        early_stop=early_stop,
        early_stop_reason=reason,
        missing_evidence_claim_ids=missing_evidence_claim_ids,
    )


# ---------------------------------------------------------------------------
# Comparator drivers
# ---------------------------------------------------------------------------


class OpenCodeCompareExtractor:
    """Comparator channel backed by the A-05 controlled OpenCodeAdapter.

    The adapter's ``run_prompt`` keeps the full A-05 control contract
    (isolated sandbox, environment whitelist, timeout hard-kill, raw
    evidence files); this class only supplies the Stage 2 prompt role.
    """

    def __init__(
        self,
        adapter: OpenCodeAdapter | None = None,
        *,
        evidence_dir: str | Path,
    ) -> None:
        self.adapter = adapter or OpenCodeAdapter()
        self.evidence_dir = Path(evidence_dir)
        self.last_record: CliRunRecord | None = None

    def __call__(self, prompt: str) -> str:
        answer, record = self.adapter.run_prompt(
            prompt, tag="stage2-compare", evidence_dir=self.evidence_dir
        )
        self.last_record = record
        return answer


class CodexCompareExtractor:
    """Comparator channel via the local Codex CLI.

    Sends the comparator prompt on stdin and reads the final message
    from a temporary directory. Runs read-only without session persistence.
    """

    def __init__(
        self,
        executable: str | Path,
        *,
        model: str,
        timeout_s: float,
    ) -> None:
        self.executable = str(executable)
        self.model = model
        self.timeout_s = float(timeout_s)
        self.last_record: SimpleNamespace | None = None

    def __call__(self, prompt: str) -> str:
        with tempfile.TemporaryDirectory(
            prefix="cross-audit-codex-"
        ) as td:
            out_file = Path(td) / "last_message.txt"
            argv = [
                self.executable,
                "exec",
                "-m",
                self.model,
                "-s",
                "read-only",
                "--ephemeral",
                "--skip-git-repo-check",
                "-o",
                str(out_file),
                "-",
            ]
            started = time.monotonic()
            try:
                proc = subprocess.run(
                    argv,
                    input=prompt.encode("utf-8"),
                    capture_output=True,
                    timeout=self.timeout_s,
                    cwd=td,
                )
            except subprocess.TimeoutExpired:
                raise Stage2Error(
                    f"codex exec exceeded timeout of {self.timeout_s:g}s"
                ) from None
            except OSError as exc:
                raise Stage2Error(f"cannot start codex exec: {exc}") from exc
            duration = time.monotonic() - started
            if proc.returncode != 0:
                raise Stage2Error(
                    f"codex exec failed with code {proc.returncode}: "
                    f"{proc.stderr.decode('utf-8', 'replace')[:300]}"
                )
            try:
                answer = out_file.read_text(encoding="utf-8")
            except OSError as exc:
                raise Stage2Error(
                    f"codex exec wrote no last-message file: {exc}"
                ) from exc
            if not answer.strip():
                raise Stage2Error("codex exec produced an empty answer")
            self.last_record = SimpleNamespace(
                duration_s=round(duration, 3)
            )
            return answer


def compare_opinions(
    question: str,
    opinions: list[ModelOpinion],
    extractor: Callable[[str], str],
    *,
    accounting: dict | None = None,
    context_sources: tuple[SourceRef, ...] | None = None,
) -> ComparisonResult:
    """Run Stage 2 over exactly two opinions via *extractor*.

    Card-2 discipline: if the first output fails claim-id validation
    (:class:`ClaimReferenceError`), the extractor is re-asked ONCE
    with the precise validation error and the rejected output, under
    the instruction to fix only the id/reference problem — no issue
    may be dropped and no classification changed to evade the error.
    The retry passes through the exact same parse_comparison
    validation; a retry that still fails propagates the error. A
    successful retry still counts as a first-try failure in
    *accounting* (keys: first_try_failed, repair_retries,
    repair_error), which the caller copies into its channel report.
    """

    # An omitted source registry is text-only replay. Formal runs always
    # supply a registry, even if it is empty.
    alias_map, pairs = anonymize_opinions(opinions)
    prompt = build_compare_prompt(question, pairs, numbered_sources=bool(context_sources))
    if context_sources:
        registry = "\n".join(
            f"Source {number}: {ref.relative_path}"
            for number, ref in enumerate(context_sources, 1)
        )
        prompt += "\n\nNumbered bundle sources:\n" + registry
    # "First try" is a property of the channel run the accounting
    # dict belongs to: only the very first parse recorded in it may
    # set first_try_failed (later chunks / channel attempts share
    # the dict and must not rewrite that verdict).
    first_parse = (
        accounting is not None and "_parse_seen" not in accounting
    )
    if accounting is not None:
        accounting["_parse_seen"] = True
    raw_text = extractor(prompt)
    try:
        return parse_comparison(
            raw_text, question=question, alias_map=alias_map,
            context_sources=context_sources,
        )
    except ClaimReferenceError as exc:
        if accounting is not None:
            if first_parse:
                accounting["first_try_failed"] = True
            accounting["repair_retries"] = (
                accounting.get("repair_retries", 0) + 1
            )
            accounting["repair_error"] = str(exc)
        repair_prompt = (
            prompt
            + "\n\n----- CORRECTION REQUIRED -----\n"
            "Your previous output (reproduced below) was rejected "
            f"by the validator: {exc}\n"
            "Re-output the COMPLETE JSON object with the "
            "claim-id/reference problem fixed. Every claim must "
            "carry an explicit \"id\" (\"Alpha-1\", \"Alpha-2\", "
            "... for Advisor-Alpha's claims, \"Beta-1\", ... for "
            "Advisor-Beta's), the id prefix must match the claim's "
            "side, ids must be unique, and every claim_refs entry "
            "must copy one of those ids exactly. Do not drop any "
            "issue or fact_check entry, and do not change any "
            "classification to evade this error.\n\n"
            "----- REJECTED OUTPUT -----\n"
            + raw_text
        )
        raw_text = extractor(repair_prompt)
        return parse_comparison(
            raw_text, question=question, alias_map=alias_map,
            context_sources=context_sources,
        )
    except Stage2Error:
        if accounting is not None and first_parse:
            accounting["first_try_failed"] = True
            accounting["first_failure_kind"] = "schema"
        raise


def apply_comparison(
    run_dir: str | Path,
    extractor: Callable[[str], str] | Mapping[str, Callable[[str], str]],
) -> ComparisonResult:
    """Run Stage 2 over a run directory and advance its draft.

    A mapping runs the existing union path over named comparator channels.
    Loads the registered opinions from ``<run_dir>/opinions/*.json``,
    writes ``<run_dir>/stage2_comparison.json`` and moves the draft
    ``INDEPENDENT_DONE -> COMPARED -> NEEDS_VERIFICATION`` (when any
    evidence is missing or verification is required) or
    ``-> READY_FOR_REVIEW`` (early stop
    or not — Stage 3 makes the final call; an early stop only records
    that round-two follow-ups may be skipped).
    """

    run_dir = Path(run_dir)
    draft_path = run_dir / "decision_draft.json"
    opinions_dir = run_dir / "opinions"
    if not draft_path.is_file() or not opinions_dir.is_dir():
        raise Stage2Error(f"not a run directory: {run_dir}")
    draft = DecisionDraft.model_validate_json(
        draft_path.read_text(encoding="utf-8")
    )
    if draft.status != AuditStatus.INDEPENDENT_DONE:
        raise Stage2Error(
            f"stage 2 requires status INDEPENDENT_DONE, "
            f"got {draft.status.value}"
        )
    opinions: list[ModelOpinion] = []
    for advisor_id in draft.opinion_advisor_ids:
        path = opinions_dir / f"{advisor_id}.json"
        if not path.is_file():
            raise Stage2Error(f"missing opinion file: {path}")
        opinions.append(
            ModelOpinion.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        )

    input_path = run_dir / "audit_input.json"
    audit_input = AuditInput(run_id=draft.run_id, question=draft.question)
    if input_path.is_file():
        try:
            audit_input = AuditInput.model_validate_json(input_path.read_bytes())
        except ValidationError as exc:
            raise Stage2Error(f"invalid audit input: {exc}") from exc
        if (audit_input.run_id, audit_input.question) != (draft.run_id, draft.question):
            raise Stage2Error("audit input does not match the draft")
    if len({p.item_id for p in audit_input.pcl_premises}) != len(audit_input.pcl_premises):
        raise Stage2Error("duplicate PCL premise item ID")

    context_sources = tuple(audit_input.context_sources)
    if isinstance(extractor, Mapping):
        from .stage2_union import merge_comparisons

        if not extractor:
            raise Stage2Error("at least one comparator channel is required")
        results = {}
        failures = []
        for name, channel in extractor.items():
            try:
                results[name] = compare_opinions(
                    draft.question, opinions, channel, context_sources=context_sources,
                )
            except (Stage2Error, CliAdapterError) as exc:
                failures.append(f"{name}: {exc}")
        if failures:
            raise Stage2Error("comparison channel failure: " + " | ".join(failures))
        union = merge_comparisons(results)
        result = ComparisonResult(
            question=union.question,
            alias_map=results[union.channels[0]].alias_map,
            claims=[entry.claim for entry in union.claims],
            issues=[entry.issue for entry in union.issues],
            core_issue_ids=[
                f"{name}:{issue_id}" for name in union.channels
                for issue_id in results[name].core_issue_ids
            ],
            fact_check_queue=[entry.item for entry in union.fact_check_queue],
            topic_conflicts=union.topic_conflicts,
            early_stop=union.early_stop,
            early_stop_reason=union.early_stop_reason,
            missing_evidence_claim_ids=[
                entry.claim.claim_id for entry in union.claims if not entry.claim.evidence
            ],
        )
    else:
        result = compare_opinions(draft.question, opinions, extractor, context_sources=context_sources)

    disputed_claims = {
        claim_id for issue in result.issues
        if issue.category != DisagreementCategory.CONSENSUS
        for claim_id in issue.claim_ids
    }
    disputed_advisors = {
        claim.advisor_id for claim in result.claims if claim.claim_id in disputed_claims
    }
    result.pcl_premises = audit_input.pcl_premises
    result.no_pcl_premises = audit_input.no_pcl_premises
    for opinion in opinions:
        if opinion.advisor_id in disputed_advisors:
            digest = hashlib.sha256(opinion.raw_markdown.encode("utf-8")).hexdigest()
            if digest != opinion.content_sha256:
                raise Stage2Error(f"opinion content hash mismatch: {opinion.advisor_id}")
            result.dissent_originals.append(DissentOriginal(
                advisor_id=opinion.advisor_id,
                raw_markdown=opinion.raw_markdown,
                content_sha256=digest,
            ))

    (run_dir / "stage2_comparison.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    draft.issues = result.issues
    draft.transition_to(AuditStatus.COMPARED)
    if (
        result.missing_evidence_claim_ids
        or result.fact_check_queue
        or result.topic_conflicts
        or any(
            issue.category == DisagreementCategory.NEEDS_VERIFICATION
            for issue in result.issues
        )
    ):
        draft.transition_to(AuditStatus.NEEDS_VERIFICATION)
    else:
        draft.transition_to(AuditStatus.READY_FOR_REVIEW)
    draft_path.write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return result
