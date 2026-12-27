"""Command line entry point: ``python -m cross_audit ...``.

Subcommands:
- ``init``: bundle local background files into a new run directory (A-02).
- ``import-opinions``: import human-supplied Markdown answers (A-02).
- ``run-cli``: run controlled CLI adapters (agy + opencode) over a run,
  concurrently, with manual degradation on failure (A-05).
- ``compare``: Stage 2 anonymized comparison of a run's two opinions
  via the union of the OpenCode and Codex comparator channels.
- ``stage3``: Stage 3 human ruling gate — verification resolution,
  evidence send-back, approve/reject with an append-only audit log
  (A-07).
- ``export-decision``: freeze an APPROVED run into the self-contained
  decision package that PCL imports as a decision snapshot (A-08).
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

from .adapters.cli_adapter import AgyAdapter, OpenCodeAdapter
from .adapters.manual import ManualFileAdapter, OpinionImportError
from .bundler import BundlerError, bundle_files
from .decision_package import ExportError, export_decision_package
from .runner import run_cli_paths
from .schema import AuditInput, DecisionDraft, PclPremise
from .stage2_compare import (
    CodexCompareExtractor,
    OpenCodeCompareExtractor,
    Stage2Error,
    apply_comparison,
)
from .stage3_ruling import (
    RulingDecision,
    Stage3Error,
    bind_evidence,
    gate_status,
    request_evidence,
    resolve_verification,
    rule,
    supply_evidence,
)


def _derive_slug(question: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)[:40].strip("-")
    return slug or "run"


def _parse_pcl_premise(value: str) -> PclPremise:
    try:
        item_id, version, key = value.split(":", 2)
        return PclPremise(item_id=int(item_id), version=int(version), key=key)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected ITEM_ID:VERSION:KEY with positive ID and version") from exc


def _parse_pcl_premise_hash(value: str) -> tuple[int, str]:
    try:
        item_id, digest = value.split(":", 1)
        if int(item_id) <= 0 or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError
        return int(item_id), digest
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected ITEM_ID:SHA256") from exc


def _cmd_init(args: argparse.Namespace) -> int:
    try:
        bundle_text, sources = bundle_files(
            args.files, args.question, vault_id=args.vault_id
        )
    except BundlerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if len({p.item_id for p in args.pcl_premise}) != len(args.pcl_premise):
        print("error: duplicate PCL premise item ID", file=sys.stderr)
        return 2

    premise_hashes = dict(args.pcl_premise_sha256)
    if (len(premise_hashes) != len(args.pcl_premise_sha256)
            or premise_hashes.keys() != {p.item_id for p in args.pcl_premise}):
        print("error: each PCL premise needs one matching --pcl-premise-sha256 ITEM_ID:SHA256",
              file=sys.stderr)
        return 2
    premises = [
        p.model_copy(update={"content_sha256": premise_hashes[p.item_id]})
        for p in args.pcl_premise
    ]

    slug = args.slug or _derive_slug(args.question)
    if not re.fullmatch(r"[\w-][\w.-]{0,79}", slug):
        print("error: use a short slug with no path separators", file=sys.stderr)
        return 2
    run_id = f"{datetime.now():%Y%m%d-%H%M}-{slug}"
    run_dir = Path(args.runs_dir) / run_id
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"error: cannot create run directory {run_dir} ({exc})", file=sys.stderr)
        return 2

    (run_dir / "prompt_bundle.md").write_text(bundle_text, encoding="utf-8")
    audit_input = AuditInput(
        run_id=run_id,
        question=args.question,
        context_sources=[s.source_ref for s in sources],
        pcl_premises=premises,
        no_pcl_premises=args.no_pcl_premises,
    )
    (run_dir / "audit_input.json").write_text(
        audit_input.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    draft = DecisionDraft(run_id=run_id, question=args.question)
    (run_dir / "decision_draft.json").write_text(
        draft.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    print(run_dir)
    return 0


def _cmd_import_opinions(args: argparse.Namespace) -> int:
    opinions: dict[str, str] = {}
    for item in args.opinion:
        if "=" not in item:
            print(
                f"error: --opinion expects advisor_id=path, got: {item}",
                file=sys.stderr,
            )
            return 2
        advisor_id, path = item.split("=", 1)
        if advisor_id in opinions:
            print("error: duplicate advisor", file=sys.stderr)
            return 2
        opinions[advisor_id] = path

    adapter = ManualFileAdapter()
    try:
        imported = adapter.import_into_run(args.run, opinions)
    except OpinionImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for opinion in imported:
        print(f"{opinion.advisor_id} {opinion.content_sha256[:12]}")
    return 0


def _cmd_run_cli(args: argparse.Namespace) -> int:
    paths = []
    if args.mode in ("auto", "hybrid"):
        paths.append(
            (AgyAdapter(model=args.agy_model, timeout_s=args.timeout), "gemini")
        )
        paths.append(
            (
                OpenCodeAdapter(
                    model=args.opencode_model, timeout_s=args.timeout
                ),
                "deepseek",
            )
        )
    try:
        report = run_cli_paths(
            args.run,
            paths,
            mode=args.mode,
            allow_fallback=not args.no_fallback,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    failed = False
    for outcome in report.outcomes:
        line = f"{outcome.advisor_id} [{outcome.adapter}] {outcome.status}"
        if outcome.duration_s is not None:
            line += f" {outcome.duration_s:.1f}s"
        if outcome.failure_kind:
            line += f" ({outcome.failure_kind}: {outcome.failure_detail})"
        print(line)
        if outcome.status == "failed":
            failed = True
    print(f"draft: {report.draft_status}")
    return 3 if failed else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    channels = {
        "opencode": OpenCodeCompareExtractor(
            OpenCodeAdapter(model=args.opencode_model, timeout_s=args.timeout),
            evidence_dir=run_dir / "cli_evidence",
        ),
        "codex": CodexCompareExtractor(
            args.codex_executable, model=args.codex_model, timeout_s=args.timeout,
        ),
    }
    try:
        result = apply_comparison(run_dir, channels)
    except Stage2Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    draft = DecisionDraft.model_validate_json(
        (run_dir / "decision_draft.json").read_text(encoding="utf-8")
    )
    print(
        f"claims: {len(result.claims)}  issues: {len(result.issues)}  "
        f"fact-check queue: {len(result.fact_check_queue)}"
    )
    if result.missing_evidence_claim_ids:
        print(
            "missing SourceRef: " + ", ".join(result.missing_evidence_claim_ids),
            file=sys.stderr,
        )
    print(f"early_stop: {result.early_stop} ({result.early_stop_reason})")
    print(f"draft: {draft.status.value}")
    return 2 if result.missing_evidence_claim_ids else 0


def _cmd_stage3(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    try:
        if args.action == "status":
            info = gate_status(run_dir)
            for key, value in info.items():
                print(f"{key}: {value}")
            return 0
        if args.action == "resolve-verification":
            resolutions: dict[str, str] = {}
            for item in args.resolution or []:
                if "=" not in item:
                    print(
                        "error: --resolution expects ITEM_ID=note, "
                        f"got: {item}",
                        file=sys.stderr,
                    )
                    return 2
                item_id, note = item.split("=", 1)
                resolutions[item_id] = note
            event = resolve_verification(
                run_dir, actor=args.by, resolutions=resolutions
            )
        elif args.action == "bind-evidence":
            bindings = []
            for item in args.source or []:
                claim_id, separator, path = item.partition("=")
                if not separator:
                    raise Stage3Error(f"--source expects CLAIM_ID=PATH, got {item!r}")
                bindings.append((claim_id, path))
            event = bind_evidence(run_dir, actor=args.by, bindings=bindings)
        elif args.action == "request-evidence":
            event = request_evidence(
                run_dir, actor=args.by, detail=args.note or ""
            )
        elif args.action == "supply-evidence":
            event = supply_evidence(
                run_dir,
                actor=args.by,
                request_id=args.request_id or "",
                note=args.note or "",
            )
        elif args.action in ("approve", "reject"):
            event = rule(
                run_dir,
                actor=args.by,
                decision=(
                    RulingDecision.APPROVE
                    if args.action == "approve"
                    else RulingDecision.REJECT
                ),
                note=args.note or "",
            )
        else:  # pragma: no cover - argparse choices guard this
            return 2
    except Stage3Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"#{event.seq} {event.action} by {event.actor} "
        f"-> draft {event.draft_status_after.value}"
    )
    return 0


def _cmd_export_decision(args: argparse.Namespace) -> int:
    try:
        path, package, existed = export_decision_package(
            args.run, args.out
        )
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    state = "already exported (unchanged)" if existed else "exported"
    print(f"{state}: {path}")
    print(f"run_id: {package.run_id}")
    print(f"idempotency_key: {package.idempotency_key}")
    print(f"payload_sha256: {package.payload_sha256}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cross_audit",
        description="Cross-Audit: multi-model cross-review and ruling CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="create a run and bundle context files")
    p_init.add_argument("--files", nargs="+", required=True)
    p_init.add_argument("--question", required=True)
    p_init.add_argument("--slug", default=None)
    p_init.add_argument("--runs-dir", default="runs")
    p_init.add_argument("--vault-id", default="local-files")
    premise_mode = p_init.add_mutually_exclusive_group()
    premise_mode.add_argument(
        "--pcl-premise", action="append", type=_parse_pcl_premise, default=[],
        metavar="ITEM_ID:VERSION:KEY", help="exact PCL premise loaded for this decision",
    )
    premise_mode.add_argument("--no-pcl-premises", action="store_true",
                              help="declare that no PCL premises were used")
    p_init.add_argument(
        "--pcl-premise-sha256", action="append", type=_parse_pcl_premise_hash, default=[],
        metavar="ITEM_ID:SHA256", help="SHA-256 of the exact UTF-8 PCL item content",
    )
    p_init.set_defaults(func=_cmd_init)

    p_imp = sub.add_parser(
        "import-opinions", help="import Markdown opinions into a run"
    )
    p_imp.add_argument("--run", required=True)
    p_imp.add_argument(
        "--opinion",
        action="append",
        required=True,
        metavar="ADVISOR=PATH",
        help="advisor_id=path/to/answer.md (repeatable)",
    )
    p_imp.set_defaults(func=_cmd_import_opinions)

    p_cli = sub.add_parser(
        "run-cli", help="run controlled CLI adapters over a run (A-05)"
    )
    p_cli.add_argument("--run", required=True)
    p_cli.add_argument("--mode", choices=["auto", "hybrid"], default="auto")
    p_cli.add_argument("--agy-model", default=AgyAdapter.DEFAULT_MODEL)
    p_cli.add_argument("--opencode-model", default=None)
    p_cli.add_argument("--timeout", type=float, default=900.0)
    p_cli.add_argument("--no-fallback", action="store_true")
    p_cli.set_defaults(func=_cmd_run_cli)

    p_cmp = sub.add_parser(
        "compare", help="Stage 2 comparison of a run's opinions (A-06)"
    )
    p_cmp.add_argument("--run", required=True)
    p_cmp.add_argument("--opencode-model", default=None)
    p_cmp.add_argument("--codex-model", default="gpt-6.2-sol")
    p_cmp.add_argument("--codex-executable", default=str(Path.home() / ".local/bin/codex"))
    p_cmp.add_argument("--timeout", type=float, default=900.0)
    p_cmp.set_defaults(func=_cmd_compare)

    p_s3 = sub.add_parser(
        "stage3", help="Stage 3 human ruling gate (A-07)"
    )
    p_s3.add_argument("--run", required=True)
    p_s3.add_argument(
        "--action",
        required=True,
        choices=[
            "status",
            "resolve-verification",
            "bind-evidence",
            "request-evidence",
            "supply-evidence",
            "approve",
            "reject",
        ],
    )
    p_s3.add_argument("--by", default="", help="human actor (required except for status)")
    p_s3.add_argument("--note", default=None)
    p_s3.add_argument(
        "--resolution",
        action="append",
        metavar="ITEM_ID=NOTE",
        help="fact-check resolution note (repeatable)",
    )
    p_s3.add_argument(
        "--source", action="append", metavar="CLAIM_ID=PATH",
        help="bind a file to a claim missing evidence (repeatable)",
    )
    p_s3.add_argument("--request-id", default=None)
    p_s3.set_defaults(func=_cmd_stage3)

    p_exp = sub.add_parser(
        "export-decision",
        help="export an APPROVED run as a PCL decision package (A-08)",
    )
    p_exp.add_argument("--run", required=True)
    p_exp.add_argument(
        "--out",
        default=None,
        help="output path (default: <run>/decision_package.json)",
    )
    p_exp.set_defaults(func=_cmd_export_decision)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
