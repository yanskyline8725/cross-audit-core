"""Verify the public example in an isolated working directory."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def test_offline_example(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "examples", tmp_path / "examples")
    shutil.copytree(root / "cross_audit", tmp_path / "cross_audit")
    subprocess.run([sys.executable, "-m", "examples.offline"], cwd=tmp_path,
                   check=True, timeout=30)
    package, = (tmp_path / "runs").glob("*/decision_package.json")
    draft = json.loads(package.with_name("decision_draft.json").read_text(encoding="utf-8"))
    assert draft["status"] == "APPROVED"
    assert draft["human_approver"] == "simulated-reviewer"
    assert "Pause" in package.read_text(encoding="utf-8")
