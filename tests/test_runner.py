from __future__ import annotations

from pathlib import Path

from rfm.runner import run


def test_runner_smoke_lite(tmp_path: Path) -> None:
    s = run(tmp_path / "out", n_customers=300, n_transactions=2500, k=4, skip_dbscan=True, seed=1)
    assert s["n_customers"] > 0
    assert (tmp_path / "out" / "summary.json").exists()
