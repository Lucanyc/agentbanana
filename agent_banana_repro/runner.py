from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .benchmark import load_manifest
from .context import ContextFold
from .image_tools import EditorBackend, build_editor
from .metrics import otsu_background_metrics, state_scores
from .planner import PlannerConfig, build_planner
from .schemas import ActionContext, ImageContext, ToolContext


@dataclass
class RunConfig:
    manifest: Path
    output_dir: Path
    planner_provider: str = "oracle"
    planner_model: str = "gpt-5-mini"
    editor_provider: str = "local"
    editor_model: str | None = None
    limit: int | None = None


def run_benchmark(config: RunConfig) -> dict:
    sessions = load_manifest(config.manifest)
    if config.limit:
        sessions = sessions[: config.limit]
    planner = build_planner(PlannerConfig(provider=config.planner_provider, model=config.planner_model))
    editor = build_editor(config.editor_provider, config.editor_model)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = config.output_dir / "traces.jsonl"
    summary_path = config.output_dir / "summary.csv"
    rows = []
    with trace_path.open("w", encoding="utf-8") as trace:
        for session in sessions:
            context = ContextFold()
            current_image = Image.open(session.image_path).convert("RGB")
            state = session.initial_state.copy()
            source_uri = str(session.image_path)
            context.add_image(ImageContext(uri=source_uri, description="initial image", state=state.copy()))
            image_stack = [(source_uri, current_image.copy(), state.copy())]
            for turn_index, turn in enumerate(session.turns, start=1):
                before_image = current_image.copy()
                previous_state = state.copy()
                image_ctx = context.latest_image()
                action_ctx = planner.plan(turn.instruction, image_ctx, context, turn)
                if not action_ctx.tool_calls:
                    action_ctx = ActionContext(instruction=turn.instruction, intent=turn.instruction, tool_calls=turn.commands)
                for call_index, call in enumerate(action_ctx.tool_calls, start=1):
                    if call.action == "undo" and len(image_stack) > 1:
                        image_stack.pop()
                        _, current_image, state = image_stack[-1]
                        diagnostics = {"undo": True}
                    else:
                        current_image, state, diagnostics = editor.apply(current_image, state, call)
                    out_uri = str(config.output_dir / "images" / f"{session.session_id}_t{turn_index}_c{call_index}.png")
                    Path(out_uri).parent.mkdir(parents=True, exist_ok=True)
                    current_image.save(out_uri)
                    context.add_image(ImageContext(uri=out_uri, parent_uri=image_ctx.uri, transform=call.action, state=state.copy()))
                    context.add_tool(
                        ToolContext(
                            tool_name=editor.name,
                            tool_call=call,
                            input_uri=image_ctx.uri,
                            output_uri=out_uri,
                            thought=call.reason,
                            diagnostics=diagnostics,
                        )
                    )
                    image_stack.append((out_uri, current_image.copy(), state.copy()))
                    image_ctx = context.latest_image()
                fidelity = otsu_background_metrics(before_image, current_image)
                semantic = state_scores(previous_state, state, turn.target_state, action_ctx.tool_calls)
                action_ctx.image_uris.append(context.latest_image().uri)
                action_ctx.verifier_score = 0.5 * semantic["if"] + 0.5 * semantic["ic"]
                context.commit_action(action_ctx)
                row = {
                    "session_id": session.session_id,
                    "turn": turn_index,
                    "planner": config.planner_provider,
                    "planner_model": config.planner_model,
                    "editor": config.editor_provider,
                    "editor_model": config.editor_model or "",
                    **fidelity,
                    **semantic,
                    "output_uri": context.latest_image().uri,
                }
                rows.append(row)
                trace.write(json.dumps({"row": row, "action": action_ctx.to_dict(), "memory": context.folded_summary()}, ensure_ascii=False) + "\n")
    _write_summary(summary_path, rows)
    aggregate = _aggregate(rows)
    (config.output_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return {"rows": rows, "aggregate": aggregate, "trace_path": str(trace_path), "summary_path": str(summary_path)}


def _write_summary(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: list[dict]) -> dict:
    metrics = ["psnr_om", "ssim_om", "lpips_om", "if", "ic"]
    out = {"n_turns": len(rows)}
    for metric in metrics:
        vals = [row[metric] for row in rows if isinstance(row.get(metric), (int, float))]
        out[metric] = sum(vals) / len(vals) if vals else None
    return out
