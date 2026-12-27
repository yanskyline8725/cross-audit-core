"""Offline comparison tests using generated data and fake CLIs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from cross_audit import __main__ as cli
from cross_audit import stage3_ruling
from cross_audit.adapters.cli_adapter import OpenCodeAdapter
from cross_audit.bundler import read_source_file
from cross_audit.schema import (
    AuditInput,
    AuditStatus,
    ClaimItem,
    DecisionDraft,
    DisagreementCategory,
    DisagreementIssue,
    ModelOpinion,
    SourceRefV2,
)
from cross_audit.stage2_compare import (
    ALPHA,
    BETA,
    ComparisonResult,
    FactCheckItem,
    FactCheckKind,
    OpenCodeCompareExtractor,
    Stage2Error,
    anonymize_opinions,
    apply_comparison,
    build_compare_prompt,
    compare_opinions,
    decide_early_stop,
    parse_comparison,
)
from cross_audit.stage2_eval import key_tokens, score_case, topic_similarity

def make_opinion(advisor_id: str, label: str, text: str) -> ModelOpinion:
    return ModelOpinion(
        advisor_id=advisor_id,
        model_label=label,
        raw_markdown=text,
        content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        imported_via="manual",
    )


@pytest.fixture()
def opinions() -> list[ModelOpinion]:
    return [
        make_opinion(
            "gpt",
            "gpt-test (web)",
            "GPT 的独立意见：应先冻结基线。召回率已经达到 0.9。",
        ),
        make_opinion(
            "gemini",
            "gemini-test (web)",
            "Gemini 的独立意见：应先冻结基线。召回率只有 0.43。"
            "这与 gpt 的说法不同。",
        ),
    ]


class FakeExtractor:
    def __init__(self, output: str) -> None:
        self.output = output
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.output


HAPPY_JSON = json.dumps(
    {
        "claims": [
            {
                "id": "Alpha-1",
                "side": "Alpha",
                "text": "应先冻结基线再做引擎",
                "strong_assertion": False,
                "has_evidence": True,
            },
            {
                "id": "Alpha-2",
                "side": "Alpha",
                "text": "召回率只有 0.43",
                "strong_assertion": False,
                "has_evidence": True,
            },
            {
                "id": "Beta-1",
                "side": "Beta",
                "text": "应先冻结基线再做引擎",
                "strong_assertion": False,
                "has_evidence": True,
            },
            {
                "id": "Beta-2",
                "side": "Beta",
                "text": "召回率已经达到 0.9",
                "strong_assertion": True,
                "has_evidence": False,
            },
        ],
        "issues": [
            {
                "category": "CONSENSUS",
                "core": True,
                "summary": "双方一致主张先冻结基线再做引擎",
                "claim_refs": ["Alpha-1", "Beta-1"],
            },
            {
                "category": "NEEDS_VERIFICATION",
                "core": True,
                "summary": "召回率数值互相矛盾：0.43 与 0.9",
                "claim_refs": ["Alpha-2", "Beta-2"],
            },
        ],
        "fact_check": [
            {
                "kind": "CONTRADICTORY_NUMBERS",
                "claim_refs": ["Alpha-2", "Beta-2"],
                "detail": "核对召回率的真实数值与测量口径",
            }
        ],
    },
    ensure_ascii=False,
)


# ------------------------------------------------------------ anonymization


def test_alias_assignment_is_deterministic_sorted(opinions):
    alias_map, pairs = anonymize_opinions(opinions)
    # sorted by advisor_id: gemini < gpt
    assert alias_map == {"gemini": ALPHA, "gpt": BETA}
    assert [alias for alias, _ in pairs] == [ALPHA, BETA]


def test_anonymization_scrubs_identities_everywhere(opinions):
    _, pairs = anonymize_opinions(opinions)
    joined = "\n".join(text for _, text in pairs)
    lowered = joined.lower()
    assert "gemini" not in lowered
    assert "gpt" not in lowered.replace("advisor-beta", "")
    # cross-reference in the gemini text was scrubbed to the gpt alias
    assert f"这与 {BETA} 的说法不同" in pairs[0][1]
    assert ALPHA in pairs[0][1] and BETA in pairs[1][1]


def test_compare_prompt_has_adversarial_instruction_and_no_identity(
    opinions,
):
    extractor = FakeExtractor(HAPPY_JSON)
    compare_opinions("是否先冻结基线？", opinions, extractor)
    prompt = extractor.prompts[0]
    assert "PREMISE_DIFF" in prompt
    assert "NEVER manufacture consensus" in prompt
    # Failure-mode rules added after the first live replay (run-1):
    # remedy agreement masking diagnosis / evidence-premise splits.
    assert "Diagnose before remedy" in prompt
    assert "Evidence asymmetry is a premise difference" in prompt
    assert "Mandatory self-check" in prompt
    assert "Factual disputes stay NEEDS_VERIFICATION" in prompt
    assert ALPHA in prompt and BETA in prompt
    lowered = prompt.lower()
    assert "gemini" not in lowered
    assert "gpt-test" not in lowered


def test_anonymize_rejects_wrong_opinion_count(opinions):
    with pytest.raises(Stage2Error):
        anonymize_opinions(opinions[:1])
    with pytest.raises(Stage2Error):
        anonymize_opinions(opinions + opinions[:1])


# ------------------------------------------------------------------ parsing


def test_parse_happy_path_deanonymizes_claims(opinions):
    alias_map, _ = anonymize_opinions(opinions)
    result = parse_comparison(
        HAPPY_JSON, question="是否先冻结基线？", alias_map=alias_map
    )
    assert [c.claim_id for c in result.claims] == [
        "alpha-1",
        "alpha-2",
        "beta-1",
        "beta-2",
    ]
    by_id = {c.claim_id: c for c in result.claims}
    assert by_id["alpha-1"].advisor_id == "gemini"
    assert by_id["beta-2"].advisor_id == "gpt"
    assert by_id["beta-2"].is_strong_assertion is True
    assert [i.category for i in result.issues] == [
        DisagreementCategory.CONSENSUS,
        DisagreementCategory.NEEDS_VERIFICATION,
    ]
    assert result.core_issue_ids == ["issue-1", "issue-2"]
    assert result.issues[0].claim_ids == ["alpha-1", "beta-1"]


def _scoped_payload(issues):
    data = json.loads(HAPPY_JSON)
    data["issues"] = issues
    return json.dumps(data, ensure_ascii=False)


def test_issue_scope_defaults_to_subtopic(opinions):
    """A2-1: archived-style output without scope parses as subtopic."""
    alias_map, _ = anonymize_opinions(opinions)
    result = parse_comparison(HAPPY_JSON, question="q", alias_map=alias_map)
    assert [i.scope for i in result.issues] == ["subtopic", "subtopic"]


def test_issue_scope_verdict_parsed(opinions):
    alias_map, _ = anonymize_opinions(opinions)
    payload = _scoped_payload([
        {"category": "CONSENSUS", "core": True, "scope": "verdict",
         "summary": "双方一致主张先冻结基线再做引擎",
         "claim_refs": ["Alpha-1", "Beta-1"]},
        {"category": "NEEDS_VERIFICATION", "core": True,
         "scope": "subtopic", "summary": "召回率数值互相矛盾",
         "claim_refs": ["Alpha-2", "Beta-2"]},
    ])
    result = parse_comparison(payload, question="q", alias_map=alias_map)
    assert [i.scope for i in result.issues] == ["verdict", "subtopic"]


def test_issue_scope_unknown_rejected(opinions):
    alias_map, _ = anonymize_opinions(opinions)
    payload = _scoped_payload([
        {"category": "CONSENSUS", "core": True, "scope": "overall",
         "summary": "x", "claim_refs": ["Alpha-1", "Beta-1"]},
    ])
    with pytest.raises(Stage2Error):
        parse_comparison(payload, question="q", alias_map=alias_map)


def test_issue_scope_two_verdicts_rejected(opinions):
    alias_map, _ = anonymize_opinions(opinions)
    payload = _scoped_payload([
        {"category": "CONSENSUS", "core": True, "scope": "verdict",
         "summary": "x", "claim_refs": ["Alpha-1", "Beta-1"]},
        {"category": "CONSENSUS", "core": False, "scope": "verdict",
         "summary": "y", "claim_refs": ["Alpha-2", "Beta-2"]},
    ])
    with pytest.raises(Stage2Error):
        parse_comparison(payload, question="q", alias_map=alias_map)


def test_backstop_queues_unqueued_strong_assertion(opinions):
    """The model flagged beta-2 strong/no-evidence but only queued the
    number contradiction; the deterministic backstop must add it."""
    alias_map, _ = anonymize_opinions(opinions)
    result = parse_comparison(
        HAPPY_JSON, question="q", alias_map=alias_map
    )
    kinds = [(item.kind, item.claim_ids) for item in result.fact_check_queue]
    assert (FactCheckKind.CONTRADICTORY_NUMBERS, ["alpha-2", "beta-2"]) in kinds
    assert (
        FactCheckKind.STRONG_ASSERTION_NO_EVIDENCE,
        ["beta-2"],
    ) in kinds
    assert result.early_stop is False


def test_parse_tolerates_code_fences(opinions):
    alias_map, _ = anonymize_opinions(opinions)
    result = parse_comparison(
        f"```json\n{HAPPY_JSON}\n```", question="q", alias_map=alias_map
    )
    assert len(result.claims) == 4


def test_parse_rejects_garbage_and_unknown_refs(opinions):
    alias_map, _ = anonymize_opinions(opinions)
    with pytest.raises(Stage2Error):
        parse_comparison("no json here", question="q", alias_map=alias_map)
    bad = json.dumps(
        {
            "claims": [
                {"side": "Alpha", "text": "x", "strong_assertion": False,
                 "has_evidence": True}
            ],
            "issues": [
                {"category": "CONSENSUS", "core": True, "summary": "s",
                 "claim_refs": ["Alpha-9"]}
            ],
            "fact_check": [],
        }
    )
    with pytest.raises(Stage2Error):
        parse_comparison(bad, question="q", alias_map=alias_map)
    bad_side = json.dumps(
        {"claims": [{"side": "Gamma", "text": "x"}], "issues": []}
    )
    with pytest.raises(Stage2Error):
        parse_comparison(bad_side, question="q", alias_map=alias_map)


# --------------------------------------------------------------- early stop


def _issue(issue_id: str, category: DisagreementCategory) -> DisagreementIssue:
    return DisagreementIssue(
        issue_id=issue_id,
        category=category,
        claim_ids=["alpha-1"],
        summary="s",
    )


def test_early_stop_fires_on_clean_core_consensus():
    issues = [_issue("issue-1", DisagreementCategory.CONSENSUS)]
    stop, _ = decide_early_stop(issues, ["issue-1"], [])
    assert stop is True


def test_early_stop_blocked_by_verification_issue():
    issues = [
        _issue("issue-1", DisagreementCategory.CONSENSUS),
        _issue("issue-2", DisagreementCategory.NEEDS_VERIFICATION),
    ]
    stop, reason = decide_early_stop(issues, ["issue-1", "issue-2"], [])
    assert stop is False and "NEEDS_VERIFICATION" in reason


def test_early_stop_blocked_by_nonempty_queue():
    issues = [_issue("issue-1", DisagreementCategory.CONSENSUS)]
    queue = [
        FactCheckItem(
            item_id="fc-1",
            kind=FactCheckKind.CONTRADICTORY_NUMBERS,
            claim_ids=["alpha-1"],
            detail="d",
        )
    ]
    stop, _ = decide_early_stop(issues, ["issue-1"], queue)
    assert stop is False


def test_early_stop_blocked_by_core_route_but_not_by_side_route():
    core_route = [
        _issue("issue-1", DisagreementCategory.CONSENSUS),
        _issue("issue-2", DisagreementCategory.ROUTE_TRADE_OFF),
    ]
    stop, _ = decide_early_stop(core_route, ["issue-1", "issue-2"], [])
    assert stop is False
    side_route = [
        _issue("issue-1", DisagreementCategory.CONSENSUS),
        _issue("issue-2", DisagreementCategory.ROUTE_TRADE_OFF),
    ]
    stop, _ = decide_early_stop(side_route, ["issue-1"], [])
    assert stop is True


def test_early_stop_needs_a_core_issue():
    issues = [_issue("issue-1", DisagreementCategory.CONSENSUS)]
    stop, _ = decide_early_stop(issues, [], [])
    assert stop is False


CONSENSUS_JSON = json.dumps(
    {
        "claims": [
            {"id": "Alpha-1", "side": "Alpha", "text": "先冻结基线", "strong_assertion": False,
             "has_evidence": True},
            {"id": "Beta-1", "side": "Beta", "text": "先冻结基线", "strong_assertion": False,
             "has_evidence": True},
        ],
        "issues": [
            {"category": "CONSENSUS", "core": True,
             "summary": "双方一致先冻结基线",
             "claim_refs": ["Alpha-1", "Beta-1"]}
        ],
        "fact_check": [],
    },
    ensure_ascii=False,
)


@pytest.fixture
def source_ref():
    return SourceRefV2(
        vault_id="vault", relative_path="baseline.md", heading_path=[],
        line_start=1, line_end=1, content_sha256="a" * 64,
        source_hash="a" * 64, trust="untrusted_external",
    )


def _cited_consensus():
    raw = json.loads(CONSENSUS_JSON)
    for claim in raw["claims"]:
        claim["source_numbers"] = [1]
    return raw


def test_compare_opinions_early_stop_end_to_end(opinions, source_ref):
    result = compare_opinions(
        "是否先冻结基线？", opinions, FakeExtractor(json.dumps(_cited_consensus())),
        context_sources=(source_ref,),
    )
    assert result.early_stop is True
    assert result.fact_check_queue == []


# ------------------------------------------------------------ run directory


def _make_run(tmp_path: Path, opinions: list[ModelOpinion]) -> Path:
    run_dir = tmp_path / "runs" / "20261123-0100-stage2"
    (run_dir / "opinions").mkdir(parents=True)
    draft = DecisionDraft(run_id=run_dir.name, question="是否先冻结基线？")
    for opinion in opinions:
        (run_dir / "opinions" / f"{opinion.advisor_id}.md").write_text(
            opinion.raw_markdown, encoding="utf-8"
        )
        (run_dir / "opinions" / f"{opinion.advisor_id}.json").write_text(
            opinion.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        draft.opinion_advisor_ids = [
            *draft.opinion_advisor_ids,
            opinion.advisor_id,
        ]
    draft.transition_to(AuditStatus.INDEPENDENT_DONE)
    (run_dir / "decision_draft.json").write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return run_dir


def _write_audit_input(run_dir, source_ref):
    draft = DecisionDraft.model_validate_json((run_dir / "decision_draft.json").read_bytes())
    audit_input = AuditInput(
        run_id=draft.run_id, question=draft.question, context_sources=[source_ref],
    )
    (run_dir / "audit_input.json").write_text(audit_input.model_dump_json(), encoding="utf-8")


def test_apply_comparison_ready_for_review(tmp_path, opinions, source_ref):
    run_dir = _make_run(tmp_path, opinions)
    _write_audit_input(run_dir, source_ref)
    result = apply_comparison(run_dir, FakeExtractor(json.dumps(_cited_consensus())))
    assert result.early_stop is True
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    assert draft.status == AuditStatus.READY_FOR_REVIEW
    assert len(draft.issues) == 1
    saved = json.loads(
        (run_dir / "stage2_comparison.json").read_text(encoding="utf-8")
    )
    assert saved["early_stop"] is True


def test_apply_comparison_needs_verification(tmp_path, opinions):
    run_dir = _make_run(tmp_path, opinions)
    apply_comparison(run_dir, FakeExtractor(HAPPY_JSON))
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    assert draft.status == AuditStatus.NEEDS_VERIFICATION


def test_apply_comparison_rejects_wrong_status(tmp_path, opinions):
    run_dir = _make_run(tmp_path, opinions)
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    draft.transition_to(AuditStatus.COMPARED)
    (run_dir / "decision_draft.json").write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(Stage2Error):
        apply_comparison(run_dir, FakeExtractor(CONSENSUS_JSON))


# ------------------------------------------------------- real channel (fake)


def test_opencode_extractor_via_fake_cli(tmp_path):
    script = tmp_path / "fake-opencode"
    payload = json.dumps(
        {"type": "text", "sessionID": "ses_fake",
         "part": {"type": "text", "text": CONSENSUS_JSON}}
    )
    script.write_text(
        f"#!{sys.executable}\nimport json\nprint({payload!r})\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    adapter = OpenCodeAdapter(executable=script, model="fake/model")
    extractor = OpenCodeCompareExtractor(
        adapter, evidence_dir=tmp_path / "evidence"
    )
    answer = extractor("any prompt")
    assert json.loads(answer)["issues"][0]["category"] == "CONSENSUS"
    assert extractor.last_record is not None
    assert extractor.last_record.adapter == "opencode"
    raw = Path(extractor.last_record.raw_stdout_path)
    assert raw.is_file() and "ses_fake" in raw.read_text(encoding="utf-8")


# ------------------------------------------------------------------- scorer


def test_key_tokens_and_similarity():
    tokens = key_tokens("R2 基准 18/23，Score=0.7826，Demo 任务")
    assert "18/23" in tokens and "0.7826" in tokens
    assert "r2" in tokens and "demo" in tokens
    jaccard, shared = topic_similarity(
        "哈希单点化是否严格等价", "哈希单点化是否严格等价"
    )
    assert jaccard == 1.0


def test_extract_json_object_tolerates_raw_control_chars() -> None:
    # A3-3: eco-channel outputs sometimes carry literal newlines
    # inside string values; strict JSON rejects them, the lenient
    # retry must recover the object unchanged in meaning.
    from cross_audit.stage2_compare import _extract_json_object

    raw = '{"claims": [{"id": "Alpha-1", "text": "line one\nline two"}]}'
    data = _extract_json_object(raw)
    assert data["claims"][0]["text"] == "line one\nline two"


def test_extract_json_object_still_rejects_garbage() -> None:
    from cross_audit.stage2_compare import Stage2Error, _extract_json_object

    with pytest.raises(Stage2Error, match="not valid JSON"):
        _extract_json_object('{"claims": [}')
    with pytest.raises(Stage2Error, match="no JSON object"):
        _extract_json_object("no json here")
def test_comparison_binds_only_cited_bundle_sources(tmp_path, opinions):
    from cross_audit.bundler import bundle_files

    sources = [tmp_path / "first.md", tmp_path / "second.md"]
    for path in sources:
        path.write_text(path.stem + "\n", encoding="utf-8")
    _, files = bundle_files(sources, "q?")
    refs = tuple(source.source_ref for source in files)
    raw = json.loads(CONSENSUS_JSON)
    raw["claims"][0]["source_numbers"] = [2, 2]
    raw["claims"][1]["source_numbers"] = [1]
    result = compare_opinions(
        "q?", opinions, FakeExtractor(json.dumps(raw)), context_sources=refs,
    )
    assert result.claims[0].evidence == [refs[1]]
    assert result.claims[1].evidence == [refs[0]]
    assert result.issues[0].evidence == [refs[1], refs[0]]
    assert not result.missing_evidence_claim_ids

    raw["claims"][0]["source_numbers"] = [3]
    with pytest.raises(Stage2Error, match="unknown Source 3"):
        compare_opinions(
            "q?", opinions, FakeExtractor(json.dumps(raw)), context_sources=refs,
        )


def test_legacy_source_ref_is_not_promoted_to_v2_evidence(opinions):
    from cross_audit.schema import SourceRef

    legacy = SourceRef(
        vault_id="vault", relative_path="old.md", heading_path=[],
        line_start=1, line_end=1, content_sha256="a" * 64,
    )
    raw = json.loads(CONSENSUS_JSON)
    for claim in raw["claims"]:
        claim["source_numbers"] = [1]
    result = compare_opinions(
        "q?", opinions, FakeExtractor(json.dumps(raw)), context_sources=(legacy,),
    )
    assert all(not item.evidence for item in [*result.claims, *result.issues])
    assert result.missing_evidence_claim_ids == ["alpha-1", "beta-1"]
    with pytest.raises(Stage2Error, match="missing SourceRef evidence"):
        result.require_evidence()


def test_v2_approval_requires_keyed_pcl_premises(tmp_path, opinions):
    from argparse import ArgumentTypeError

    from cross_audit.__main__ import _parse_pcl_premise
    from cross_audit.bundler import bundle_files

    source = tmp_path / "source.md"
    source.write_text("冻结后的基线\n", encoding="utf-8")
    _, files = bundle_files([source], "q?")
    raw = json.loads(CONSENSUS_JSON)
    for claim in raw["claims"]:
        claim["source_numbers"] = [1]
    result = compare_opinions(
        "q?", opinions, FakeExtractor(json.dumps(raw)), context_sources=(files[0].source_ref,),
    )
    result.pcl_premises = []
    with pytest.raises(Stage2Error, match="content-bound PCL premises"):
        result.require_evidence()
    with pytest.raises(ArgumentTypeError, match="ITEM_ID:VERSION:KEY"):
        _parse_pcl_premise("1:1")
    premise = _parse_pcl_premise("1:1:ledger:baseline")
    result.pcl_premises = [premise]
    with pytest.raises(Stage2Error, match="content-bound PCL premises"):
        result.require_evidence()
    result.pcl_premises = [premise.model_copy(update={"content_sha256": "a" * 64})]
    result.require_evidence()
    assert result.pcl_premises[0].model_dump() == {
        "item_id": 1, "version": 1, "key": "ledger:baseline", "content_sha256": "a" * 64,
    }


def test_build_compare_prompt_defines_source_numbers(opinions):
    _, pairs = anonymize_opinions(opinions)
    prompt = build_compare_prompt("q?", pairs, numbered_sources=True)
    assert '"source_numbers": [1]' in prompt
    assert 'every claim must include "source_numbers"' in prompt


def test_strong_assertion_without_bound_source_is_queued(opinions, source_ref):
    raw = _cited_consensus()
    raw["claims"][0].update(strong_assertion=True, has_evidence=True, source_numbers=[])
    result = compare_opinions(
        "q?", opinions, FakeExtractor(json.dumps(raw)), context_sources=(source_ref,),
    )
    assert result.missing_evidence_claim_ids == ["alpha-1"]
    assert [(item.kind, item.claim_ids) for item in result.fact_check_queue] == [
        (FactCheckKind.STRONG_ASSERTION_NO_EVIDENCE, ["alpha-1"]),
    ]


def test_missing_source_blocks_consensus_early_stop_and_review(tmp_path, opinions, source_ref):
    run_dir = _make_run(tmp_path, opinions)
    _write_audit_input(run_dir, source_ref)
    raw = _cited_consensus()
    raw["claims"][0]["source_numbers"] = []
    result = apply_comparison(run_dir, FakeExtractor(json.dumps(raw)))
    draft = DecisionDraft.model_validate_json((run_dir / "decision_draft.json").read_bytes())
    assert result.issues[0].category == DisagreementCategory.CONSENSUS
    assert result.fact_check_queue == []
    assert result.missing_evidence_claim_ids == ["alpha-1"]
    assert result.early_stop is False
    assert "missing SourceRef" in result.early_stop_reason
    assert draft.status == AuditStatus.NEEDS_VERIFICATION


@pytest.mark.parametrize("failed", [None, "codex", "opencode"])
def test_compare_cli_runs_named_union_and_reports_channel_failure(
    tmp_path, opinions, source_ref, failed, monkeypatch, capsys,
):
    from cross_audit import __main__ as cli

    run_dir = _make_run(tmp_path, opinions)
    _write_audit_input(run_dir, source_ref)
    opencode_raw = _cited_consensus()
    codex_raw = _cited_consensus()
    opencode_raw["issues"][0]["summary"] = "OpenCode evidence"
    codex_raw["issues"][0]["summary"] = "Codex evidence"
    opencode = tmp_path / "fake-opencode"
    opencode_event = json.dumps({
        "type": "text", "part": {"text": json.dumps(opencode_raw)},
    })
    opencode.write_text(
        f"#!{sys.executable}\nimport sys\n"
        'assert "Source 1: baseline.md" in sys.argv[-1]\n'
        + ('sys.exit("opencode failed")\n' if failed == "opencode" else f"print({opencode_event!r})\n"),
        encoding="utf-8",
    )
    codex = tmp_path / "fake-codex"
    codex.write_text(
        f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
        'assert "Source 1: baseline.md" in sys.stdin.read()\n'
        + ('sys.exit("codex failed")\n' if failed == "codex" else
           f'Path(sys.argv[sys.argv.index("-o") + 1]).write_text({json.dumps(codex_raw)!r}, encoding="utf-8")\n'),
        encoding="utf-8",
    )
    for script in (opencode, codex):
        script.chmod(0o755)
    monkeypatch.setattr(
        cli, "OpenCodeAdapter", lambda **kwargs: OpenCodeAdapter(executable=opencode, **kwargs),
    )

    code = cli.main(["compare", "--run", str(run_dir), "--codex-executable", str(codex)])
    comparison_path = run_dir / "stage2_comparison.json"
    draft = DecisionDraft.model_validate_json((run_dir / "decision_draft.json").read_bytes())
    if failed:
        assert code != 0
        assert f"channel failure: {failed}:" in capsys.readouterr().err
        assert not comparison_path.exists()
        assert draft.status == AuditStatus.INDEPENDENT_DONE
    else:
        assert code == 0
        assert draft.status == AuditStatus.READY_FOR_REVIEW
        saved = json.loads(comparison_path.read_bytes())
        assert {issue["issue_id"]: issue["summary"] for issue in saved["issues"]} == {
            "opencode:issue-1": "OpenCode evidence",
            "codex:issue-1": "Codex evidence",
        }
        assert all(claim["evidence"] for claim in saved["claims"])


def test_text_only_replay_preserves_early_stop_and_ignores_unbound_numbers(opinions):
    raw = _cited_consensus()
    raw["claims"][0].update(strong_assertion=True, has_evidence=True)

    def extractor(prompt):
        assert "source_numbers" not in prompt
        assert "Numbered bundle sources" not in prompt
        return json.dumps(raw)

    results = {name: compare_opinions("q?", opinions, extractor) for name in ("codex", "opencode")}
    for result in results.values():
        assert result.early_stop
        assert not result.fact_check_queue
        assert not result.missing_evidence_claim_ids
        assert all(not claim.evidence for claim in result.claims)
    from cross_audit.stage2_union import merge_comparisons

    assert merge_comparisons(results).early_stop


def test_formal_compare_with_empty_source_registry_stays_strict(tmp_path, opinions):
    run_dir = _make_run(tmp_path, opinions)
    raw = _cited_consensus()
    with pytest.raises(Stage2Error, match="unknown Source 1"):
        apply_comparison(run_dir, FakeExtractor(json.dumps(raw)))
    for claim in raw["claims"]:
        claim["source_numbers"] = []
    result = apply_comparison(run_dir, FakeExtractor(json.dumps(raw)))
    assert set(result.missing_evidence_claim_ids) == {"alpha-1", "beta-1"}
    assert not result.early_stop
    draft = DecisionDraft.model_validate_json((run_dir / "decision_draft.json").read_bytes())
    assert draft.status == AuditStatus.NEEDS_VERIFICATION


def test_formal_dual_channel_cli_rejects_empty_claims(tmp_path, opinions, monkeypatch, capsys):
    from cross_audit import __main__ as cli

    run_dir = _make_run(tmp_path, opinions)
    draft_path = run_dir / "decision_draft.json"
    before = draft_path.read_bytes()
    monkeypatch.setattr(cli, "OpenCodeCompareExtractor", lambda *a, **kw: FakeExtractor('{"claims":[]}'))
    monkeypatch.setattr(cli, "CodexCompareExtractor", lambda *a, **kw: FakeExtractor('{"claims":[]}'))
    assert cli.main(["compare", "--run", str(run_dir)]) == 2
    assert "comparator returned no claims" in capsys.readouterr().err
    assert draft_path.read_bytes() == before
    assert not (run_dir / "stage2_comparison.json").exists()


def test_resolve_verification_cannot_bypass_missing_sources(tmp_path, opinions, source_ref):
    from cross_audit.stage3_ruling import RulingDecision, resolve_verification, rule, Stage3Error

    run_dir = _make_run(tmp_path, opinions)
    _write_audit_input(run_dir, source_ref)
    raw = _cited_consensus()
    raw["claims"][0].update(strong_assertion=True, source_numbers=[])
    result = apply_comparison(run_dir, FakeExtractor(json.dumps(raw)))
    assert result.fact_check_queue
    resolutions = {item.item_id: "Reviewed" for item in result.fact_check_queue}
    event = resolve_verification(run_dir, actor="reviewer", resolutions=resolutions)
    assert event.draft_status_after == AuditStatus.NEEDS_VERIFICATION
    draft = DecisionDraft.model_validate_json((run_dir / "decision_draft.json").read_bytes())
    assert draft.status == AuditStatus.NEEDS_VERIFICATION
    with pytest.raises(Stage3Error, match="missing SourceRef"):
        rule(run_dir, actor="reviewer", decision=RulingDecision.APPROVE)


@pytest.fixture
def unbound_run(tmp_path, opinions):
    run_dir = _make_run(tmp_path, opinions)
    audit_input = AuditInput(
        run_id=run_dir.name, question="是否先冻结基线？", no_pcl_premises=True,
    )
    (run_dir / "audit_input.json").write_text(audit_input.model_dump_json(), encoding="utf-8")
    result = apply_comparison(run_dir, FakeExtractor(CONSENSUS_JSON))
    assert result.missing_evidence_claim_ids == ["alpha-1", "beta-1"]
    for claim_id in result.missing_evidence_claim_ids:
        (run_dir / f"{claim_id}.md").write_text(f"Evidence for {claim_id}\n", encoding="utf-8")
    return run_dir


def _bind_claim(run_dir: Path, claim_id: str) -> int:
    return cli.main([
        "stage3", "--run", str(run_dir), "--action", "bind-evidence", "--by", "reviewer",
        "--source", f"{claim_id}={run_dir / (claim_id + '.md')}",
    ])


def _assert_both_bindings_committed(run_dir: Path) -> None:
    comparison = ComparisonResult.model_validate_json(
        (run_dir / "stage2_comparison.json").read_bytes(),
    )
    assert not comparison.missing_evidence_claim_ids
    for claim in comparison.claims:
        source = read_source_file(run_dir / f"{claim.claim_id}.md")
        assert claim.evidence == [source.source_ref]
    draft = DecisionDraft.model_validate_json((run_dir / "decision_draft.json").read_bytes())
    assert draft.issues == comparison.issues
    assert draft.status == AuditStatus.READY_FOR_REVIEW
    events = stage3_ruling.read_log(run_dir)
    assert [(e.seq, e.action, e.items) for e in events] == [
        (1, "sources_bound", ["alpha-1"]), (2, "sources_bound", ["beta-1"]),
    ]
    assert events[0].draft_status_after == AuditStatus.NEEDS_VERIFICATION
    assert events[1].draft_status_after == draft.status
    assert events[1].note == comparison.approval_evidence_ref()


def test_stage3_overlapping_bindings_preserve_both_claims(unbound_run, monkeypatch):
    first_has_snapshot = Event()
    second_blocked_or_finished = Event()
    flock = fcntl.flock

    def pause_first(path):
        if path.name == "alpha-1.md":
            first_has_snapshot.set()
            assert second_blocked_or_finished.wait(timeout=5)
        return read_source_file(path)

    def observe_contention(fd, operation):
        if operation == fcntl.LOCK_EX and first_has_snapshot.is_set():
            try:
                flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                second_blocked_or_finished.set()
            else:
                return
        flock(fd, operation)

    def bind_second():
        try:
            return _bind_claim(unbound_run, "beta-1")
        finally:
            # Without serialization the second action finishes before the first resumes.
            second_blocked_or_finished.set()

    monkeypatch.setattr(stage3_ruling, "read_source_file", pause_first)
    monkeypatch.setattr(fcntl, "flock", observe_contention)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_bind_claim, unbound_run, "alpha-1")
        assert first_has_snapshot.wait(timeout=5)
        second = pool.submit(bind_second)
        assert first.result(timeout=5) == second.result(timeout=5) == 0

    _assert_both_bindings_committed(unbound_run)


@pytest.mark.parametrize("fail_after_log", [False, True])
def test_stage3_interrupted_binding_recovers_without_duplicate_event(
    unbound_run, monkeypatch, capsys, fail_after_log,
):
    assert _bind_claim(unbound_run, "alpha-1") == 0
    log_path = unbound_run / stage3_ruling.LOG_FILE
    log_before = log_path.read_bytes()
    replace_file = stage3_ruling._replace_file

    def interrupt_commit(path, content):
        if not fail_after_log and path.name == stage3_ruling.DRAFT_FILE:
            raise OSError("simulated interruption before publishing the draft")
        replace_file(path, content)
        if fail_after_log and path.name == stage3_ruling.LOG_FILE:
            raise OSError("simulated interruption after publishing the log")

    with monkeypatch.context() as patch:
        patch.setattr(stage3_ruling, "_replace_file", interrupt_commit)
        assert _bind_claim(unbound_run, "beta-1") == 2
    assert "simulated interruption" in capsys.readouterr().err
    if fail_after_log:
        assert len(log_path.read_bytes().splitlines()) == 2
    else:
        assert log_path.read_bytes() == log_before

    status = stage3_ruling.gate_status(unbound_run)
    assert status["draft_status"] == AuditStatus.READY_FOR_REVIEW.value
    assert status["events"] == 2
    assert not (unbound_run / stage3_ruling._PENDING_FILE).exists()
    assert log_path.read_bytes().startswith(log_before)
    _assert_both_bindings_committed(unbound_run)
