"""Acceptance tests for card A-02: bundler + ManualFileAdapter + CLI.

Covers deterministic bundling, line-number injection, SHA-256 snapshot
consistency, strict UTF-8 validation, lossless manual opinion import,
on-disk run layout, state machine advancement and failure paths.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cross_audit.__main__ import main
from cross_audit.adapters.manual import ManualFileAdapter, OpinionImportError
from cross_audit.bundler import BundlerError, bundle_files, read_source_file
from cross_audit.schema import AuditStatus, DecisionDraft, ModelOpinion

OPINION_TEXT = (
    "# 答卷\n"
    "\n"
    "结论：采用方案 A。  \n"  # trailing spaces must survive
    "\n"
    "```python\n"
    "print('证据代码块')\n"
    "```\n"
    "\n"
    "中文结尾行\n"
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- bundler


def test_bundle_is_deterministic(tmp_path: Path) -> None:
    f = _write(tmp_path / "a.md", "第一行\n第二行\n")
    bundle1, _ = bundle_files([f], "问题？")
    bundle2, _ = bundle_files([f], "问题？")
    assert bundle1 == bundle2


def test_bundle_line_number_injection(tmp_path: Path) -> None:
    f = _write(tmp_path / "a.md", "alpha\nbeta\ngamma\n")
    bundle, _ = bundle_files([f], "q")
    assert "1 | alpha" in bundle
    assert "2 | beta" in bundle
    assert "3 | gamma" in bundle
    assert "## Question" in bundle


def test_bundle_hash_matches_raw_bytes(tmp_path: Path) -> None:
    f = _write(tmp_path / "a.md", "内容带中文\n第二行\n")
    expected = hashlib.sha256(f.read_bytes()).hexdigest()
    bundle, sources = bundle_files([f], "q")
    assert f"content_sha256: {expected}" in bundle
    assert sources[0].content_sha256 == expected
    assert sources[0].source_ref.content_sha256 == expected
    assert sources[0].source_ref.line_start == 1
    assert sources[0].source_ref.line_end == 2


def test_bundle_rejects_invalid_utf8(tmp_path: Path) -> None:
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"\xff\xfe\x00invalid")
    with pytest.raises(BundlerError):
        bundle_files([bad], "q")


def test_bundle_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(BundlerError):
        bundle_files([tmp_path / "nope.md"], "q")


def test_read_source_file_empty(tmp_path: Path) -> None:
    f = _write(tmp_path / "empty.md", "")
    src = read_source_file(f)
    assert src.lines == [""]
    assert src.source_ref.line_end == 1


# ------------------------------------------------------- ManualFileAdapter


def test_manual_import_is_lossless(tmp_path: Path) -> None:
    f = _write(tmp_path / "gpt.md", OPINION_TEXT)
    opinion = ManualFileAdapter().import_opinion(f, "gpt-web")
    assert opinion.raw_markdown == OPINION_TEXT
    assert opinion.content_sha256 == hashlib.sha256(f.read_bytes()).hexdigest()
    assert opinion.imported_via == "manual"
    assert opinion.model_label == "gpt-web"
    assert opinion.source_ref is not None
    assert opinion.source_ref.vault_id == "manual-import"


def test_manual_import_rejects_invalid_utf8(tmp_path: Path) -> None:
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"\xff\xfe")
    with pytest.raises(OpinionImportError):
        ManualFileAdapter().import_opinion(bad, "gpt-web")


# -------------------------------------------------------------------- CLI


def _init_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "bg.md", "背景材料一行\n背景材料二行\n")
    rc = main(
        [
            "init",
            "--files",
            "bg.md",
            "--question",
            "是否采用方案 A？",
            "--slug",
            "demo",
        ]
    )
    assert rc == 0
    runs = list((tmp_path / "runs").iterdir())
    assert len(runs) == 1
    run_dir = runs[0]
    assert run_dir.name.endswith("-demo")
    assert (run_dir / "prompt_bundle.md").is_file()
    assert (run_dir / "audit_input.json").is_file()
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    assert draft.status == AuditStatus.CREATED
    bundle = (run_dir / "prompt_bundle.md").read_text(encoding="utf-8")
    assert "1 | 背景材料一行" in bundle
    return run_dir


def test_cli_init_and_import_opinions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _init_run(tmp_path, monkeypatch)
    gpt = _write(tmp_path / "gpt.md", OPINION_TEXT)
    gemini = _write(tmp_path / "gemini.md", "# 另一份答卷\n\n结论不同：先缓行。\n")

    rc = main(
        [
            "import-opinions",
            "--run",
            str(run_dir),
            "--opinion",
            f"gpt-web={gpt}",
            "--opinion",
            f"gemini-web={gemini}",
        ]
    )
    assert rc == 0

    opinions_dir = run_dir / "opinions"
    # Original bytes copied verbatim.
    assert (opinions_dir / "gpt-web.md").read_bytes() == gpt.read_bytes()
    assert (opinions_dir / "gemini-web.md").read_bytes() == gemini.read_bytes()
    # ModelOpinion JSON round-trips to an equal object.
    stored = ModelOpinion.model_validate_json(
        (opinions_dir / "gpt-web.json").read_text(encoding="utf-8")
    )
    assert stored.raw_markdown == OPINION_TEXT
    assert stored.content_sha256 == hashlib.sha256(gpt.read_bytes()).hexdigest()
    # State machine advanced and both advisors registered.
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    assert draft.status == AuditStatus.INDEPENDENT_DONE
    assert set(draft.opinion_advisor_ids) == {"gpt-web", "gemini-web"}
    assert draft.machine_verdict == "DRAFT"


def test_cli_import_into_missing_run_fails(tmp_path: Path) -> None:
    f = _write(tmp_path / "gpt.md", OPINION_TEXT)
    rc = main(
        [
            "import-opinions",
            "--run",
            str(tmp_path / "runs" / "does-not-exist"),
            "--opinion",
            f"gpt-web={f}",
        ]
    )
    assert rc == 2


def test_cli_import_missing_opinion_file_leaves_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _init_run(tmp_path, monkeypatch)
    good = _write(tmp_path / "good.md", OPINION_TEXT)
    rc = main(
        [
            "import-opinions",
            "--run",
            str(run_dir),
            "--opinion",
            f"gpt-web={good}",
            "--opinion",
            f"gemini-web={tmp_path / 'missing.md'}",
        ]
    )
    assert rc == 2
    opinions_dir = run_dir / "opinions"
    assert not opinions_dir.exists() or list(opinions_dir.iterdir()) == []
    draft = json.loads((run_dir / "decision_draft.json").read_text(encoding="utf-8"))
    assert draft["status"] == "CREATED"
