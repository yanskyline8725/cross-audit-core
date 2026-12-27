"""Tests for card A-05: controlled CLI adapters + runner orchestration.

All subprocess interaction here uses **mock fake CLI scripts** (clearly
labelled, generated per-test); the real agy/opencode end-to-end calls
are an acceptance step performed outside the unit suite.  The fake
scripts emulate the real CLIs' output formats:

- agy: one JSON object ``{"status": "SUCCESS", "response": "..."}``
- opencode: NDJSON events with ``{"type": "text", "part": {"text": ...}}``
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cross_audit.adapters.cli_adapter import (
    ENV_WHITELIST,
    AgyAdapter,
    CliAdapterError,
    CliFailureKind,
    OpenCodeAdapter,
    build_child_env,
)
from cross_audit.runner import run_cli_paths
from cross_audit.schema import DecisionDraft, ModelOpinion

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_fake_cli(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(
        f"#!{sys.executable}\n" + body, encoding="utf-8"
    )
    script.chmod(0o755)
    return script


AGY_OK = """
import json
print(json.dumps({
    "conversation_id": "fake-conv-1",
    "status": "SUCCESS",
    "response": "Independent answer from fake agy.",
    "duration_seconds": 0.01,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}))
"""

OPENCODE_OK = """
import json
events = [
    {"type": "step_start", "sessionID": "ses_fake",
     "part": {"type": "step-start"}},
    {"type": "text", "sessionID": "ses_fake",
     "part": {"type": "text", "text": "Independent answer "}},
    {"type": "text", "sessionID": "ses_fake",
     "part": {"type": "text", "text": "from fake opencode."}},
    {"type": "step_finish", "sessionID": "ses_fake",
     "part": {"type": "step-finish", "reason": "stop"}},
]
for event in events:
    print(json.dumps(event))
"""


def make_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "20261123-0000-fake-run"
    run_dir.mkdir(parents=True)
    (run_dir / "prompt_bundle.md").write_text(
        "# Prompt Bundle\n\n## Question\n\nFake question?\n",
        encoding="utf-8",
    )
    draft = DecisionDraft(run_id=run_dir.name, question="Fake question?")
    (run_dir / "decision_draft.json").write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return run_dir


# ---------------------------------------------------------------- mock scenarios


def test_agy_adapter_normal(tmp_path: Path) -> None:
    fake = make_fake_cli(tmp_path, "fake-agy", AGY_OK)
    adapter = AgyAdapter(executable=fake, model="fake-model")
    result = adapter.generate_opinion(
        "bundle text", "gemini", tmp_path / "evidence"
    )
    opinion = result.opinion
    assert opinion.raw_markdown == "Independent answer from fake agy."
    assert opinion.imported_via == "cli"
    assert opinion.model_label == "fake-model (agy CLI)"
    # Opinion validates against the A-01 contract when reloaded.
    reloaded = ModelOpinion.model_validate_json(opinion.model_dump_json())
    assert reloaded.content_sha256 == opinion.content_sha256
    # Evidence preserved verbatim.
    raw = Path(result.record.raw_stdout_path).read_bytes()
    assert b"fake-conv-1" in raw
    assert result.record.extra["conversation_id"] == "fake-conv-1"
    assert result.record.exit_code == 0


def test_opencode_adapter_normal(tmp_path: Path) -> None:
    fake = make_fake_cli(tmp_path, "fake-opencode", OPENCODE_OK)
    adapter = OpenCodeAdapter(executable=fake, model="fake/model")
    result = adapter.generate_opinion(
        "bundle text", "deepseek", tmp_path / "evidence"
    )
    assert (
        result.opinion.raw_markdown
        == "Independent answer from fake opencode."
    )
    assert result.record.extra["session_id"] == "ses_fake"


def test_adapter_timeout_is_hard_killed(tmp_path: Path) -> None:
    fake = make_fake_cli(
        tmp_path, "fake-slow", "import time\ntime.sleep(60)\n"
    )
    adapter = AgyAdapter(executable=fake, timeout_s=1.0)
    started = time.monotonic()
    with pytest.raises(CliAdapterError) as excinfo:
        adapter.generate_opinion(
            "bundle", "gemini", tmp_path / "evidence"
        )
    elapsed = time.monotonic() - started
    assert excinfo.value.kind is CliFailureKind.TIMEOUT
    assert elapsed < 20  # killed, did not wait out the 60s sleep


def test_adapter_auth_failure(tmp_path: Path) -> None:
    fake = make_fake_cli(
        tmp_path,
        "fake-auth",
        "import sys\n"
        "print('Error: not logged in. Please log in first.', "
        "file=sys.stderr)\n"
        "sys.exit(3)\n",
    )
    adapter = AgyAdapter(executable=fake)
    with pytest.raises(CliAdapterError) as excinfo:
        adapter.generate_opinion(
            "bundle", "gemini", tmp_path / "evidence"
        )
    assert excinfo.value.kind is CliFailureKind.AUTH_FAILURE


def test_adapter_nonzero_exit(tmp_path: Path) -> None:
    fake = make_fake_cli(
        tmp_path,
        "fake-boom",
        "import sys\nprint('boom', file=sys.stderr)\nsys.exit(2)\n",
    )
    adapter = OpenCodeAdapter(executable=fake, model="fake/model")
    with pytest.raises(CliAdapterError) as excinfo:
        adapter.generate_opinion(
            "bundle", "deepseek", tmp_path / "evidence"
        )
    assert excinfo.value.kind is CliFailureKind.NONZERO_EXIT


def test_adapter_truncated_output(tmp_path: Path) -> None:
    fake = make_fake_cli(
        tmp_path,
        "fake-truncated",
        "print('{\"status\": \"SUCCESS\", \"response\": \"half an ans')\n",
    )
    adapter = AgyAdapter(executable=fake)
    with pytest.raises(CliAdapterError) as excinfo:
        adapter.generate_opinion(
            "bundle", "gemini", tmp_path / "evidence"
        )
    assert excinfo.value.kind is CliFailureKind.TRUNCATED_OUTPUT


def test_adapter_empty_output(tmp_path: Path) -> None:
    fake = make_fake_cli(
        tmp_path,
        "fake-empty",
        "import json\n"
        "print(json.dumps({'status': 'SUCCESS', 'response': '   '}))\n",
    )
    adapter = AgyAdapter(executable=fake)
    with pytest.raises(CliAdapterError) as excinfo:
        adapter.generate_opinion(
            "bundle", "gemini", tmp_path / "evidence"
        )
    assert excinfo.value.kind is CliFailureKind.EMPTY_OUTPUT


# ---------------------------------------------------------------- isolation


def test_child_env_is_whitelist_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CROSS_AUDIT_PROBE_SECRET", "probe-secret-value")
    monkeypatch.setenv("OPENDESIGN_API_KEY", "must-not-be-forwarded")
    monkeypatch.setenv("SOME_RANDOM_TOKEN", "must-not-be-forwarded")
    env = build_child_env()
    assert "CROSS_AUDIT_PROBE_SECRET" not in env
    assert "OPENDESIGN_API_KEY" not in env
    assert "SOME_RANDOM_TOKEN" not in env
    assert set(env) <= set(ENV_WHITELIST)


ECHO_SURFACE = """
import json, os, sys
surface = {
    "argv": sys.argv[1:],
    "env": dict(os.environ),
    "cwd": os.getcwd(),
    "cwd_listing": sorted(os.listdir(os.getcwd())),
}
print(json.dumps({
    "status": "SUCCESS",
    "response": json.dumps(surface),
}))
"""


def test_probe_outside_sandbox_is_unreachable_via_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe file outside the sandbox never reaches the child channel.

    The adversarial fake echoes everything the adapter hands it (argv,
    environment, cwd and the cwd listing) as its answer; the probe
    token must appear in none of it, nor in the produced opinion.
    """
    token = "PROBE-TOKEN-7f3a9c1e"
    probe = tmp_path / "outside-probe.txt"
    probe.write_text(token, encoding="utf-8")
    monkeypatch.setenv("CROSS_AUDIT_PROBE_SECRET", token)
    monkeypatch.setenv("PROBE_FILE_PATH", str(probe))

    fake = make_fake_cli(tmp_path, "fake-echo", ECHO_SURFACE)
    adapter = AgyAdapter(executable=fake, model="fake-model")
    result = adapter.generate_opinion(
        "ordinary bundle text", "gemini", tmp_path / "evidence"
    )
    surface = json.loads(result.opinion.raw_markdown)

    assert token not in result.opinion.raw_markdown
    assert str(probe) not in json.dumps(surface["argv"])
    assert "CROSS_AUDIT_PROBE_SECRET" not in surface["env"]
    assert "PROBE_FILE_PATH" not in surface["env"]
    assert set(surface["env"]) <= set(ENV_WHITELIST) | {"PWD", "SHLVL", "_"}
    # The child ran in an isolated temp sandbox, not in the repo, and
    # the sandbox was cleaned up afterwards.
    sandbox = Path(surface["cwd"])
    assert sandbox != REPO_ROOT
    assert not str(sandbox).startswith(str(REPO_ROOT))
    assert surface["cwd_listing"] == []  # nothing leaked into the sandbox
    assert not sandbox.exists()
    assert result.record.sandbox_dir == str(sandbox)


def test_adapter_writes_nothing_into_repo(tmp_path: Path) -> None:
    def git_status() -> str:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout

    before = git_status()
    fake = make_fake_cli(tmp_path, "fake-agy2", AGY_OK)
    adapter = AgyAdapter(executable=fake, model="fake-model")
    adapter.generate_opinion("bundle", "gemini", tmp_path / "evidence")
    assert git_status() == before


def test_agy_argv_has_no_dangerous_flags() -> None:
    adapter = AgyAdapter(model="gemini-4-neon-high")
    argv = adapter.build_argv("prompt")
    assert "--dangerously-skip-permissions" not in argv
    assert "--continue" not in argv
    assert "--conversation" not in argv
    assert argv[1] == "-p"
    assert "--sandbox" in argv


# ---------------------------------------------------------------- runner


def test_runner_dual_success_advances_draft(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    agy = AgyAdapter(
        executable=make_fake_cli(tmp_path, "r-agy", AGY_OK),
        model="fake-model",
    )
    oc = OpenCodeAdapter(
        executable=make_fake_cli(tmp_path, "r-oc", OPENCODE_OK),
        model="fake/model",
    )
    report = run_cli_paths(
        run_dir, [(agy, "gemini"), (oc, "deepseek")], mode="auto"
    )
    assert [o.status for o in report.outcomes] == ["ok", "ok"]
    assert report.draft_status == "INDEPENDENT_DONE"
    for advisor in ("gemini", "deepseek"):
        opinion = ModelOpinion.model_validate_json(
            (run_dir / "opinions" / f"{advisor}.json").read_text(
                encoding="utf-8"
            )
        )
        assert opinion.imported_via == "cli"
        assert (run_dir / "cli_evidence" / f"{advisor}.raw.stdout").is_file()
        assert (run_dir / "cli_evidence" / f"{advisor}.meta.json").is_file()
    saved = json.loads(
        (run_dir / "cli_run_report.json").read_text(encoding="utf-8")
    )
    assert saved["run_id"] == run_dir.name


def test_runner_degrades_to_manual_drop(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    (run_dir / "manual").mkdir()
    (run_dir / "manual" / "gemini.md").write_text(
        "Human-supplied Gemini answer.\n", encoding="utf-8"
    )
    failing = make_fake_cli(
        tmp_path,
        "r-fail",
        "import sys\n"
        "print('Error: not logged in.', file=sys.stderr)\n"
        "sys.exit(3)\n",
    )
    agy = AgyAdapter(executable=failing)
    oc = OpenCodeAdapter(
        executable=make_fake_cli(tmp_path, "r-oc2", OPENCODE_OK),
        model="fake/model",
    )
    report = run_cli_paths(
        run_dir, [(agy, "gemini"), (oc, "deepseek")], mode="hybrid"
    )
    by_id = {o.advisor_id: o for o in report.outcomes}
    assert by_id["gemini"].status == "degraded-manual"
    assert by_id["gemini"].failure_kind == "auth_failure"
    assert by_id["gemini"].imported_via == "manual"
    assert by_id["deepseek"].status == "ok"
    opinion = ModelOpinion.model_validate_json(
        (run_dir / "opinions" / "gemini.json").read_text(encoding="utf-8")
    )
    assert opinion.imported_via == "manual"
    assert opinion.raw_markdown == "Human-supplied Gemini answer.\n"
    assert report.draft_status == "INDEPENDENT_DONE"


def test_runner_failure_without_drop_fabricates_nothing(
    tmp_path: Path,
) -> None:
    run_dir = make_run_dir(tmp_path)
    failing = make_fake_cli(
        tmp_path,
        "r-fail2",
        "import sys\nprint('boom', file=sys.stderr)\nsys.exit(2)\n",
    )
    agy = AgyAdapter(executable=failing)
    oc = OpenCodeAdapter(executable=failing, model="fake/model")
    report = run_cli_paths(
        run_dir, [(agy, "gemini"), (oc, "deepseek")], mode="auto"
    )
    assert [o.status for o in report.outcomes] == ["failed", "failed"]
    assert all(
        o.failure_kind == "nonzero_exit" for o in report.outcomes
    )
    assert report.draft_status == "CREATED"  # never advanced on failure
    opinions_dir = run_dir / "opinions"
    assert not opinions_dir.exists() or not list(opinions_dir.iterdir())


def test_runner_runs_paths_concurrently(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    slow_agy = AGY_OK.replace(
        "import json", "import json, time\ntime.sleep(2)"
    )
    slow_oc = OPENCODE_OK.replace(
        "import json", "import json, time\ntime.sleep(2)"
    )
    agy = AgyAdapter(
        executable=make_fake_cli(tmp_path, "r-slow-agy", slow_agy),
        model="fake-model",
    )
    oc = OpenCodeAdapter(
        executable=make_fake_cli(tmp_path, "r-slow-oc", slow_oc),
        model="fake/model",
    )
    started = time.monotonic()
    report = run_cli_paths(
        run_dir, [(agy, "gemini"), (oc, "deepseek")], mode="auto"
    )
    elapsed = time.monotonic() - started
    assert [o.status for o in report.outcomes] == ["ok", "ok"]
    assert elapsed < 3.8  # serial execution would take >= 4s
