import json
from pathlib import Path

from agent_banana_repro.paper_results import compare_with_paper


def test_compare_with_paper(tmp_path: Path) -> None:
    agg = tmp_path / "aggregate.json"
    agg.write_text(json.dumps({"n_turns": 3, "psnr_om": 1.0, "ssim_om": 0.5, "lpips_om": None, "if": 0.9, "ic": 0.8}))
    result = compare_with_paper(agg, tmp_path / "out")
    assert Path(result["csv_path"]).exists()
    assert Path(result["markdown_path"]).exists()
    assert len(result["rows"]) == 5
