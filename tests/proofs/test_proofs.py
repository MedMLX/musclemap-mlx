"""Verify SMT-LIB 2 invariants with Z3."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).parent
PROOF_FILES = sorted(PROOFS_DIR.glob("*.smt2"))


@pytest.mark.parametrize("proof", PROOF_FILES, ids=lambda path: path.stem)
def test_smt2_proof_is_unsat(proof: Path) -> None:
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not found on PATH")
    assert "(check-sat)" in proof.read_text(encoding="utf-8")
    result = subprocess.run(
        [z3, "-T:10", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
    )
    statuses = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert statuses, f"No check-sat output from {proof.name}"
    assert all(status == "unsat" for status in statuses), f"{proof.name}: {statuses}"
