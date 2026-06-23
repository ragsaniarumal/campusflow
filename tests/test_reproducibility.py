from pathlib import Path
import hashlib

from campusflow.analyze import run_analysis


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_demo_outputs_are_reproducible(tmp_path):
    out = tmp_path / "artifacts"
    run_analysis(out, weeks=4)
    first = {p.name: _hash(p) for p in out.glob("*.csv")}
    run_analysis(out, weeks=4)
    second = {p.name: _hash(p) for p in out.glob("*.csv")}
    assert first == second
