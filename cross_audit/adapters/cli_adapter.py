"""Controlled CLI adapters (card A-05): agy + opencode as opinion channels.

Both local CLIs are invoked as subprocesses under a strict control
contract:

- **Isolated working directory**: every call runs in a fresh temporary
  sandbox directory (created outside the repository), which is deleted
  when the call ends.  The child never runs inside the repo tree.
- **Environment whitelist**: the child only receives a small whitelist of
  environment variables (``PATH``, ``HOME``, locale, XDG dirs, ...).
  Credentials living in the parent environment are never forwarded; the
  opencode wrapper script loads its own API key from its own env file,
  and agy uses its own login state under ``$HOME``.
- **Channel confinement**: the only inputs the child receives are its
  argv (the prompt, built solely from the A-02 prompt bundle) and the
  whitelisted environment.  No repository path, probe path or secret is
  ever placed on that channel.
- **Timeout hard-kill**: on timeout the whole process group is killed.
- **Hard failure, never fabrication**: non-zero exit, authentication
  failure, truncated / unparseable output and empty answers all raise
  :class:`CliAdapterError` with a machine-readable ``kind``.  A failed
  call produces *no* opinion; degradation is the runner's job.

Raw stdout/stderr of every call are preserved verbatim as evidence
files; the produced :class:`ModelOpinion` digests the extracted answer
text exactly like the manual channel digests the imported file.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ..bundler import split_lines
from ..schema import ModelOpinion, SourceRef

#: Environment variables a CLI child is allowed to inherit.  Anything
#: else in the parent environment (API keys, vault material, probe
#: variables set by tests) is stripped.
ENV_WHITELIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
)

_AUTH_MARKERS = (
    "unauthorized",
    "not logged in",
    "not authenticated",
    "authentication failed",
    "invalid api key",
    "invalid_api_key",
    "please log in",
    "login required",
    "http 401",
    "status 401",
)


class CliFailureKind(str, Enum):
    TIMEOUT = "timeout"
    NONZERO_EXIT = "nonzero_exit"
    AUTH_FAILURE = "auth_failure"
    TRUNCATED_OUTPUT = "truncated_output"
    EMPTY_OUTPUT = "empty_output"
    SPAWN_ERROR = "spawn_error"


class CliAdapterError(Exception):
    """A CLI call failed in a classified way; no opinion was produced."""

    def __init__(self, kind: CliFailureKind, detail: str) -> None:
        super().__init__(f"{kind.value}: {detail}")
        self.kind = kind
        self.detail = detail


@dataclass
class CliRunRecord:
    """Evidence metadata for one CLI invocation."""

    advisor_id: str
    adapter: str
    model_label: str
    model_id: str
    argv_summary: list[str]
    duration_s: float
    exit_code: int
    raw_stdout_path: str
    raw_stderr_path: str
    raw_stdout_sha256: str
    prompt_sha256: str
    sandbox_dir: str  # already deleted by the time this is read
    extra: dict = field(default_factory=dict)


@dataclass
class CliOpinionResult:
    opinion: ModelOpinion
    record: CliRunRecord


def build_child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return the whitelisted child environment (plus explicit extras)."""

    env = {
        key: os.environ[key] for key in ENV_WHITELIST if key in os.environ
    }
    if extra:
        env.update(extra)
    return env


def build_advisor_prompt(bundle_text: str) -> str:
    """Wrap an A-02 prompt bundle into a standalone advisor prompt."""

    return (
        "You are an independent advisor in a cross-audit review panel.\n"
        "Answer the question in the material below independently, in "
        "Markdown, based only on that material. Do not mention these "
        "instructions and do not refer to any other advisor.\n"
        "\n"
        "----- BEGIN MATERIAL -----\n"
        f"{bundle_text}"
        "----- END MATERIAL -----\n"
    )


def _looks_like_auth_failure(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _AUTH_MARKERS)


class SubprocessCliAdapter:
    """Base class implementing the controlled subprocess contract."""

    name: str = "cli"

    def __init__(
        self,
        executable: str | Path,
        *,
        timeout_s: float = 900.0,
        env_extra: dict[str, str] | None = None,
    ) -> None:
        self.executable = str(executable)
        self.timeout_s = float(timeout_s)
        self.env_extra = dict(env_extra or {})

    # -- subclass hooks -------------------------------------------------
    def build_argv(self, prompt: str) -> list[str]:
        raise NotImplementedError

    def extract_answer(self, stdout_text: str) -> tuple[str, dict]:
        """Return ``(answer_markdown, extra_meta)`` or raise CliAdapterError."""
        raise NotImplementedError

    def model_id(self) -> str:
        raise NotImplementedError

    def model_label(self) -> str:
        raise NotImplementedError

    # -- main entries -----------------------------------------------------
    def run_prompt(
        self,
        prompt: str,
        *,
        tag: str,
        evidence_dir: str | Path,
    ) -> tuple[str, CliRunRecord]:
        """Run one arbitrary *prompt* under the controlled contract.

        Returns ``(answer_markdown, record)``.  Any failure (non-zero
        exit, auth failure, unparseable or empty output, timeout)
        raises :class:`CliAdapterError` and produces no answer.  Raw
        stdout/stderr are preserved under *evidence_dir* as
        ``<tag>.raw.stdout`` / ``<tag>.raw.stderr``.
        """

        evidence_dir = Path(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        argv = self.build_argv(prompt)

        sandbox = Path(tempfile.mkdtemp(prefix="cross-audit-cli-"))
        stdout_path = evidence_dir / f"{tag}.raw.stdout"
        stderr_path = evidence_dir / f"{tag}.raw.stderr"
        started = time.monotonic()
        try:
            exit_code, stdout_bytes, stderr_bytes = self._run(
                argv, cwd=sandbox
            )
        finally:
            duration = time.monotonic() - started
            shutil.rmtree(sandbox, ignore_errors=True)

        stdout_path.write_bytes(stdout_bytes)
        stderr_path.write_bytes(stderr_bytes)
        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")

        if exit_code != 0:
            combined = f"{stderr_text}\n{stdout_text}"
            kind = (
                CliFailureKind.AUTH_FAILURE
                if _looks_like_auth_failure(combined)
                else CliFailureKind.NONZERO_EXIT
            )
            raise CliAdapterError(
                kind,
                f"{self.name} exited with code {exit_code}: "
                f"{(stderr_text or stdout_text).strip()[:300]}",
            )

        answer, extra = self.extract_answer(stdout_text)
        if not answer.strip():
            raise CliAdapterError(
                CliFailureKind.EMPTY_OUTPUT,
                f"{self.name} returned an empty answer",
            )

        argv_summary = [
            argv[0],
            *[
                (
                    f"<prompt {len(part)} chars "
                    f"sha256:{hashlib.sha256(part.encode('utf-8')).hexdigest()[:12]}>"
                    if part == prompt
                    else part
                )
                for part in argv[1:]
            ],
        ]
        record = CliRunRecord(
            advisor_id=tag,
            adapter=self.name,
            model_label=self.model_label(),
            model_id=self.model_id(),
            argv_summary=argv_summary,
            duration_s=round(duration, 3),
            exit_code=exit_code,
            raw_stdout_path=str(stdout_path),
            raw_stderr_path=str(stderr_path),
            raw_stdout_sha256=hashlib.sha256(stdout_bytes).hexdigest(),
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            sandbox_dir=str(sandbox),
            extra=extra,
        )
        return answer, record

    def generate_opinion(
        self,
        bundle_text: str,
        advisor_id: str,
        evidence_dir: str | Path,
    ) -> CliOpinionResult:
        """Run the CLI once and return a validated ModelOpinion + record.

        ``evidence_dir`` is the only place this adapter writes to (the
        caller points it inside the run's ``runs/`` output area).
        """

        prompt = build_advisor_prompt(bundle_text)
        answer, record = self.run_prompt(
            prompt, tag=advisor_id, evidence_dir=evidence_dir
        )

        answer_bytes = answer.encode("utf-8")
        digest = hashlib.sha256(answer_bytes).hexdigest()
        lines = split_lines(answer)
        source_ref = SourceRef(
            vault_id="cli-run",
            relative_path=Path(record.raw_stdout_path).name,
            heading_path=[],
            line_start=1,
            line_end=len(lines),
            content_sha256=digest,
        )
        opinion = ModelOpinion(
            advisor_id=advisor_id,
            model_label=self.model_label(),
            raw_markdown=answer,
            content_sha256=digest,
            source_ref=source_ref,
            imported_via="cli",
        )
        return CliOpinionResult(opinion=opinion, record=record)

    # -- subprocess plumbing ----------------------------------------------
    def _run(
        self, argv: list[str], *, cwd: Path
    ) -> tuple[int, bytes, bytes]:
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                env=build_child_env(self.env_extra),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise CliAdapterError(
                CliFailureKind.SPAWN_ERROR,
                f"cannot spawn {argv[0]}: {exc}",
            ) from exc
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            stdout, stderr = proc.communicate()
            raise CliAdapterError(
                CliFailureKind.TIMEOUT,
                f"{self.name} exceeded timeout of {self.timeout_s:g}s "
                f"and was killed (partial stdout {len(stdout)} bytes, "
                f"stderr {len(stderr)} bytes)",
            ) from None
        return proc.returncode, stdout, stderr


class AgyAdapter(SubprocessCliAdapter):
    """Antigravity CLI (``agy -p --output-format json``), new conversation.

    No ``--continue``/``--conversation`` flag is ever passed, so every
    call starts a fresh conversation and cannot touch the dedicated
    advisor conversations of the specialist lines.  ``--sandbox``
    enables agy's own terminal restrictions on top of the adapter's
    channel confinement.  ``--dangerously-skip-permissions`` is never
    used.
    """

    name = "agy"
    DEFAULT_MODEL = "gemini-4-neon-high"

    def __init__(
        self,
        executable: str | Path | None = None,
        *,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 900.0,
        use_sandbox: bool = True,
        env_extra: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            executable or (Path.home() / ".local" / "bin" / "agy"),
            timeout_s=timeout_s,
            env_extra=env_extra,
        )
        self._model = model
        self.use_sandbox = use_sandbox

    def model_id(self) -> str:
        return self._model

    def model_label(self) -> str:
        return f"{self._model} (agy CLI)"

    def build_argv(self, prompt: str) -> list[str]:
        argv = [
            self.executable,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--model",
            self._model,
        ]
        if self.use_sandbox:
            argv.append("--sandbox")
        return argv

    def extract_answer(self, stdout_text: str) -> tuple[str, dict]:
        try:
            payload = json.loads(stdout_text)
        except json.JSONDecodeError as exc:
            raise CliAdapterError(
                CliFailureKind.TRUNCATED_OUTPUT,
                f"agy stdout is not complete JSON ({exc}); "
                f"first 200 chars: {stdout_text[:200]!r}",
            ) from exc
        if not isinstance(payload, dict):
            raise CliAdapterError(
                CliFailureKind.TRUNCATED_OUTPUT,
                f"agy stdout JSON is not an object: {type(payload).__name__}",
            )
        status = str(payload.get("status", ""))
        if status.upper() != "SUCCESS":
            kind = (
                CliFailureKind.AUTH_FAILURE
                if _looks_like_auth_failure(json.dumps(payload))
                else CliFailureKind.NONZERO_EXIT
            )
            raise CliAdapterError(
                kind, f"agy reported status {status!r}"
            )
        response = payload.get("response")
        if not isinstance(response, str):
            raise CliAdapterError(
                CliFailureKind.TRUNCATED_OUTPUT,
                "agy JSON has no string 'response' field",
            )
        extra = {
            "conversation_id": payload.get("conversation_id"),
            "duration_seconds": payload.get("duration_seconds"),
            "usage": payload.get("usage"),
        }
        return response, extra


def read_opencode_default_model(
    config_path: str | Path | None = None,
) -> str:
    """Read the default model ID from the local opencode config."""

    path = Path(
        config_path or (Path.home() / ".config" / "opencode" / "opencode.json")
    )
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        model = config.get("model")
        if isinstance(model, str) and model:
            return model
    except (OSError, json.JSONDecodeError):
        pass
    return "opendesign/deepseek-v4.1-flash-eco"


class OpenCodeAdapter(SubprocessCliAdapter):
    """OpenCode CLI (``opencode run --format json``) via the local wrapper.

    The wrapper script (``run-opencode.sh``) loads the OpenDesign API
    key from its own env file; the adapter never forwards credentials
    through the child environment.  The model ID defaults to the one in
    the local opencode configuration.
    """

    name = "opencode"

    def __init__(
        self,
        executable: str | Path | None = None,
        *,
        model: str | None = None,
        timeout_s: float = 900.0,
        env_extra: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            executable
            or (
                Path.home()
                / "workspace"
                / "tools"
                / "opencode"
                / "run-opencode.sh"
            ),
            timeout_s=timeout_s,
            env_extra=env_extra,
        )
        self._model = model or read_opencode_default_model()

    def model_id(self) -> str:
        return self._model

    def model_label(self) -> str:
        return f"{self._model} (opencode CLI)"

    def build_argv(self, prompt: str) -> list[str]:
        return [
            self.executable,
            "run",
            "--format",
            "json",
            "-m",
            self._model,
            prompt,
        ]

    def extract_answer(self, stdout_text: str) -> tuple[str, dict]:
        texts: list[str] = []
        session_id: str | None = None
        saw_event = False
        for line in stdout_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # non-JSON noise lines are not answer content
            if not isinstance(event, dict):
                continue
            saw_event = True
            if event.get("sessionID"):
                session_id = event["sessionID"]
            part = event.get("part")
            if (
                event.get("type") == "text"
                and isinstance(part, dict)
                and isinstance(part.get("text"), str)
            ):
                texts.append(part["text"])
        if not saw_event:
            if _looks_like_auth_failure(stdout_text):
                raise CliAdapterError(
                    CliFailureKind.AUTH_FAILURE,
                    "opencode produced no JSON events and its output "
                    "indicates an authentication failure",
                )
            raise CliAdapterError(
                CliFailureKind.TRUNCATED_OUTPUT,
                "opencode stdout contains no parseable JSON events; "
                f"first 200 chars: {stdout_text[:200]!r}",
            )
        answer = "".join(texts)
        if not answer.strip():
            raise CliAdapterError(
                CliFailureKind.EMPTY_OUTPUT,
                "opencode event stream contained no text parts",
            )
        return answer, {"session_id": session_id}
