"""Every command-line entry point must print ``--help`` without crashing.

Regression: several evaluation scripts used to crash on ``--help`` because an
unescaped ``%LOCALAPPDATA%`` in an argparse help string was treated as a
format directive.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted(
    path
    for path in (ROOT / "evaluation").glob("*.py")
    if path.name != "eval_common.py"
) + [
    ROOT / "scripts" / "backup_db.py",
    ROOT / "scripts" / "restore_db.py",
    ROOT / "scripts" / "verify_backup.py",
    ROOT / "scripts" / "make_demo_db.py",
]
MODULES = [
    "referral_finder.classify",
    "referral_finder.llm.cli",
    "referral_finder.llm.report",
    "referral_finder.llm.recover_alerts",
    "referral_finder.llm.smoke",
    "referral_finder.analytics",
    "referral_finder.retention",
    "referral_finder.health",
    "referral_finder.selftest_chats",
]


def _run(args):
    env_path = str(ROOT / "src")
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (env_path, env.get("PYTHONPATH", "")) if part
    )
    return subprocess.run(
        [sys.executable, *args, "--help"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_script_help(script):
    result = _run([str(script)])
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


@pytest.mark.parametrize("module", MODULES)
def test_module_help(module):
    result = _run(["-m", module])
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()
