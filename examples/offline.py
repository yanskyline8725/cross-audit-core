"""Replay a synthetic decision. No models, accounts, or live approvals."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from cross_audit.decision_package import export_decision_package
from cross_audit.stage2_compare import apply_comparison
from cross_audit.stage3_ruling import RulingDecision, rule


def cli(*args):
    return subprocess.check_output(
        [sys.executable, "-m", "cross_audit", *map(str, args)], text=True
    ).strip()


def main():
    slug = "demo-" + datetime.now(timezone.utc).strftime("%S%f")
    run = Path(cli("init", "--files", "examples/policy.md", "--question",
                   "Should we pause the pilot?", "--slug", slug, "--no-pcl-premises"))
    cli("import-opinions", "--run", run, "--opinion", "reviewer-a=examples/a.md",
        "--opinion", "reviewer-b=examples/b.md")
    # Deliberately fixed extractor output. The workflow and checks are real.
    response = {
        "claims": [
            {"id": f"{side}-1", "side": side, "text": "Pause the pilot.",
             "strong_assertion": False, "has_evidence": True, "source_numbers": [1]}
            for side in ("Alpha", "Beta")
        ],
        "issues": [{"category": "CONSENSUS", "core": True,
                    "summary": "Pause until errors fall below the limit.",
                    "claim_refs": ["Alpha-1", "Beta-1"]}],
        "fact_check": [],
    }
    apply_comparison(run, lambda prompt: json.dumps(response))
    print("Synthetic run:", run)
    print("Before demo approval:", json.loads((run / "decision_draft.json").read_text(
        encoding="utf-8"))["status"])
    rule(run, actor="simulated-reviewer", decision=RulingDecision.APPROVE,
         note="Example only. Threshold and two sample reviews checked.")
    result, _, _ = export_decision_package(run)
    print("Synthetic decision:", result)


if __name__ == "__main__":
    main()
