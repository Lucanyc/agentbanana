from pathlib import Path

from agent_banana_repro.benchmark import create_smoke_hdd
from agent_banana_repro.runner import RunConfig, run_benchmark


def test_smoke_pipeline(tmp_path: Path) -> None:
    manifest = create_smoke_hdd(tmp_path)
    result = run_benchmark(
        RunConfig(
            manifest=manifest,
            output_dir=tmp_path / "run",
            planner_provider="oracle",
            editor_provider="local",
        )
    )
    assert result["aggregate"]["n_turns"] == 3
    assert result["aggregate"]["if"] >= 0.99
    assert result["aggregate"]["ic"] >= 0.99
    assert (tmp_path / "run" / "summary.csv").exists()
