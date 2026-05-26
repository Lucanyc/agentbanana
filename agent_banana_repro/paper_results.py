from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PAPER_HDD_TABLE2 = {
    "ICEdit": {"psnr_om": 29.21, "ssim_om": 0.80, "lpips_om": 0.14, "if": 0.595, "ic": 0.687, "4k": False},
    "Qwen-Image": {"psnr_om": 23.62, "ssim_om": 0.80, "lpips_om": 0.14, "if": 0.845, "ic": 0.807, "4k": False},
    "OmniGen2": {"psnr_om": 23.59, "ssim_om": 0.72, "lpips_om": 0.23, "if": 0.545, "ic": 0.655, "4k": False},
    "BAGEL": {"psnr_om": 26.93, "ssim_om": 0.79, "lpips_om": 0.17, "if": 0.676, "ic": 0.723, "4k": False},
    "Step1X-Edit": {"psnr_om": 25.82, "ssim_om": 0.77, "lpips_om": 0.19, "if": 0.808, "ic": 0.797, "4k": True},
    "FLUX.1 Kontext [Pro]": {"psnr_om": 25.98, "ssim_om": 0.74, "lpips_om": 0.17, "if": 0.845, "ic": 0.702, "4k": False},
    "GPT Image 1 [High]": {"psnr_om": 19.20, "ssim_om": 0.54, "lpips_om": 0.33, "if": 0.882, "ic": 0.727, "4k": False},
    "Nano Banana Pro": {"psnr_om": 26.62, "ssim_om": 0.72, "lpips_om": 0.14, "if": 0.911, "ic": 0.861, "4k": True},
    "Agent Banana (paper)": {"psnr_om": 28.40, "ssim_om": 0.84, "lpips_om": 0.12, "if": 0.849, "ic": 0.871, "4k": True},
}


METRICS = ["psnr_om", "ssim_om", "lpips_om", "if", "ic"]


def compare_with_paper(local_aggregate_path: Path, output_dir: Path, local_name: str = "Local reimplementation") -> dict[str, Any]:
    local = json.loads(local_aggregate_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    paper_row = PAPER_HDD_TABLE2["Agent Banana (paper)"]

    rows = []
    for metric in METRICS:
        local_value = local.get(metric)
        paper_value = paper_row.get(metric)
        delta = None
        if isinstance(local_value, (int, float)) and isinstance(paper_value, (int, float)):
            delta = local_value - paper_value
        rows.append(
            {
                "metric": metric,
                "paper_agent_banana_hdd_bench": paper_value,
                "local_value": local_value,
                "delta_local_minus_paper": delta,
                "higher_is_better": metric != "lpips_om",
                "directly_comparable": False,
                "reason": "Local run uses synthetic HDD-compatible smoke data; paper uses unreleased 96-session 4K HDD-Bench.",
            }
        )

    csv_path = output_dir / "paper_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = output_dir / "PAPER_COMPARISON.md"
    md_path.write_text(_markdown(local_name, local_aggregate_path, local, rows), encoding="utf-8")
    return {"csv_path": str(csv_path), "markdown_path": str(md_path), "rows": rows}


def _markdown(local_name: str, local_aggregate_path: Path, local: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Agent Banana Paper Comparison",
        "",
        "This compares the local reimplementation run against the Agent Banana row reported in Table 2 of arXiv:2602.09084.",
        "",
        "**Important:** this is a pipeline comparison, not an apples-to-apples benchmark replication. The official Agent Banana code and HDD-Bench data are not public in the current upstream repository; the local run below uses an HDD-compatible synthetic smoke benchmark.",
        "",
        f"- Local run: `{local_name}`",
        f"- Local aggregate: `{local_aggregate_path}`",
        f"- Local turns: `{local.get('n_turns')}`",
        "- Paper benchmark: HDD-Bench, 96 curated three-turn 4K sessions",
        "- Paper backbone: GPT-5-mini planner/executor with visual editing tools including Nano Banana Pro",
        "",
        "| Metric | Paper Agent Banana | Local | Delta | Directly comparable |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {_fmt(row['paper_agent_banana_hdd_bench'])} | {_fmt(row['local_value'])} | {_fmt(row['delta_local_minus_paper'])} | no |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The local implementation validates the framework wiring: planning, Context Folding, Image Layer Decomposition, symbolic IF/IC scoring, and Otsu-masked fidelity metrics. Because the official HDD-Bench images/states and Nano Banana Pro execution setup are unavailable, the numeric deltas above should not be used as claims of outperforming or underperforming the paper.",
            "",
            "Once official HDD-Bench is released, rerun the same command with the official manifest and regenerate this comparison. At that point the overlapping metrics become directly comparable.",
        ]
    )
    return "\n".join(lines) + "\n"


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
