"""Core data contracts and review state machine for Cross-Audit.

The ``SourceRef`` contract is shared by three projects (Cross-Audit, JVault
Governance Engine and PCL Ledger).  Its JSON field names and semantics must
never change incompatibly; see ``docs/sourceref-contract.md``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

_HEX_SHA256_PATTERN = r"^[0-9a-f]{64}$"


class IllegalTransitionError(Exception):
    """Raised when an audit status transition is not allowed."""


class SourceRef(BaseModel):
    """Immutable reference to a fragment of source text.

    The six fields form a cross-project contract and must not be renamed,
    removed or given different semantics.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    vault_id: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    heading_path: list[str]
    line_start: int = Field(ge=1)
    line_end: int
    content_sha256: str = Field(pattern=_HEX_SHA256_PATTERN)

    @field_validator("relative_path")
    @classmethod
    def _relative_path_uses_forward_slashes(cls, value: str) -> str:
        if "\\" in value:
            raise ValueError("relative_path must use '/' as separator")
        return value

    @model_validator(mode="after")
    def _line_range_is_ordered(self) -> "SourceRef":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class SourceRefV2(SourceRef):
    """SourceRef with whole-source identity and declared trust metadata."""

    source_hash: str | None = Field(pattern=_HEX_SHA256_PATTERN)
    trust: Literal["untrusted_external"] | None


class PclPremise(BaseModel):
    """The exact ledger row and version loaded as a decision premise."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: int = Field(strict=True, gt=0)
    version: int = Field(strict=True, gt=0)
    key: str = Field(min_length=1, pattern=r"\S")
    content_sha256: str | None = Field(default=None, pattern=_HEX_SHA256_PATTERN)


class AuditInput(BaseModel):
    """Input package for one audit run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    context_sources: list[SourceRefV2 | SourceRef] = Field(default_factory=list)
    pcl_premises: list[PclPremise] = Field(default_factory=list)
    no_pcl_premises: bool = False
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ModelOpinion(BaseModel):
    """One independent answer supplied by a model / channel."""

    model_config = ConfigDict(extra="forbid")

    advisor_id: str = Field(min_length=1)
    model_label: str = Field(min_length=1)
    raw_markdown: str
    content_sha256: str = Field(pattern=_HEX_SHA256_PATTERN)
    source_ref: SourceRef | None = None
    imported_via: Literal["manual", "cli", "file-drop"] = "manual"


class ClaimItem(BaseModel):
    """A single claim extracted from a model opinion."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    advisor_id: str
    text: str = Field(min_length=1)
    evidence: list[SourceRefV2 | SourceRef] = Field(default_factory=list)
    is_strong_assertion: bool = False


class DisagreementCategory(str, Enum):
    """Alignment category for a disagreement issue."""

    CONSENSUS = "CONSENSUS"
    PREMISE_DIFF = "PREMISE_DIFF"
    ROUTE_TRADE_OFF = "ROUTE_TRADE_OFF"
    NEEDS_VERIFICATION = "NEEDS_VERIFICATION"


def without_v1_issue_scope(payload: dict) -> dict:
    """Normalize the internal issue field used by historical v1 writers."""
    issues = payload.get("issues")
    if not isinstance(issues, list):
        return payload
    return {
        **payload,
        "issues": [
            {key: value for key, value in issue.items() if key != "scope"}
            if isinstance(issue, dict) else issue
            for issue in issues
        ],
    }


class DisagreementIssue(BaseModel):
    """One aligned disagreement between model opinions."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str = Field(min_length=1)
    category: DisagreementCategory
    claim_ids: list[str] = Field(min_length=1)
    summary: str = Field(min_length=1)
    evidence: list[SourceRefV2 | SourceRef] = Field(default_factory=list)
    # A2-1: internal issue-scope slot. "verdict" marks the single
    # overall-verdict issue; everything else is "subtopic". Archived
    # outputs predate the field and default to "subtopic".
    scope: str = Field(default="subtopic")


class AuditStatus(str, Enum):
    """State of a decision draft / review sheet."""

    CREATED = "CREATED"
    INDEPENDENT_DONE = "INDEPENDENT_DONE"
    COMPARED = "COMPARED"
    NEEDS_VERIFICATION = "NEEDS_VERIFICATION"
    READY_FOR_REVIEW = "READY_FOR_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


_ALLOWED_TRANSITIONS: dict[AuditStatus, frozenset[AuditStatus]] = {
    AuditStatus.CREATED: frozenset({AuditStatus.INDEPENDENT_DONE}),
    AuditStatus.INDEPENDENT_DONE: frozenset({AuditStatus.COMPARED}),
    AuditStatus.COMPARED: frozenset(
        {AuditStatus.NEEDS_VERIFICATION, AuditStatus.READY_FOR_REVIEW}
    ),
    AuditStatus.NEEDS_VERIFICATION: frozenset(
        {AuditStatus.READY_FOR_REVIEW}
    ),
    # A-07: Stage 3 may send a review-ready draft back for more
    # evidence (READY_FOR_REVIEW -> NEEDS_VERIFICATION); the existing
    # NEEDS_VERIFICATION -> READY_FOR_REVIEW edge is the return path
    # once the evidence is supplied.
    AuditStatus.READY_FOR_REVIEW: frozenset(
        {
            AuditStatus.APPROVED,
            AuditStatus.REJECTED,
            AuditStatus.NEEDS_VERIFICATION,
        }
    ),
    AuditStatus.APPROVED: frozenset(),
    AuditStatus.REJECTED: frozenset(),
}

_HUMAN_DECISION_STATUSES = frozenset(
    {AuditStatus.APPROVED, AuditStatus.REJECTED}
)


class DecisionDraft(BaseModel):
    """Review sheet carrying machine output and the review state machine.

    Machine output is always a draft: ``machine_verdict`` is locked to
    ``"DRAFT"`` at the type level.  Status changes must go through
    :meth:`transition_to`.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    run_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    status: AuditStatus = AuditStatus.CREATED
    opinion_advisor_ids: list[str] = Field(default_factory=list)
    issues: list[DisagreementIssue] = Field(default_factory=list)
    machine_verdict: Literal["DRAFT"] = "DRAFT"
    human_approver: str | None = None

    _transitioning: bool = PrivateAttr(default=False)

    def __setattr__(self, name: str, value: object) -> None:
        if (
            name == "status"
            and "status" in self.__dict__
            and not self._transitioning
        ):
            raise IllegalTransitionError(
                "status must only be changed via transition_to()"
            )
        super().__setattr__(name, value)

    def transition_to(
        self,
        new_status: AuditStatus,
        *,
        human_approver: str | None = None,
    ) -> None:
        """Advance the review state machine or raise IllegalTransitionError."""

        if not isinstance(new_status, AuditStatus):
            try:
                new_status = AuditStatus(new_status)
            except (TypeError, ValueError) as exc:
                raise IllegalTransitionError(
                    f"unknown audit status: {new_status!r}"
                ) from exc

        allowed = _ALLOWED_TRANSITIONS[self.status]
        if new_status not in allowed:
            raise IllegalTransitionError(
                f"illegal transition: {self.status.value} -> {new_status.value}"
            )

        if new_status in _HUMAN_DECISION_STATUSES:
            if human_approver is None or not human_approver.strip():
                raise IllegalTransitionError(
                    f"transition to {new_status.value} requires a non-empty "
                    "human_approver"
                )

        self._transitioning = True
        try:
            self.status = new_status
            if new_status in _HUMAN_DECISION_STATUSES:
                self.human_approver = human_approver
        finally:
            self._transitioning = False
