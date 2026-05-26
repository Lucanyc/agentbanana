from __future__ import annotations

import base64
import csv
import json
import mimetypes
import os
import re
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from datasets import load_dataset
from openai import OpenAI
from PIL import Image
from tqdm import tqdm


DEFAULT_DATASET = "SWE-bench/SWE-bench_Multimodal"
DEFAULT_MODEL = "openai/openai/gpt-5.4"
SPLITS = ("dev", "test")


SYSTEM_PROMPT = """You are running the vanilla Agent Banana framework on SWE-bench Multimodal.

Use Agent Banana's high-level reasoning style: inspect the text and visual context,
fold the observed evidence into a short repair intent, and emit a final atomic
software patch. Do not assume access to a shell, repository search, tests, or any
specialized SWE-bench tool.

Return only a unified git diff. Do not include markdown fences or explanations.
If the issue and screenshots are insufficient for a safe patch, return an empty
response rather than inventing repository internals.
"""


@dataclass
class SweMMRunConfig:
    data_dir: Path
    output_dir: Path
    dataset: str = DEFAULT_DATASET
    split: str = "all"
    model: str = DEFAULT_MODEL
    limit: int | None = None
    workers: int = 1
    max_images: int = 3
    max_prompt_chars: int = 12000
    max_output_tokens: int = 6000
    temperature: float | None = None
    overwrite: bool = False
    include_hints: bool = False


def prepare_swebench_multimodal(
    data_dir: Path,
    dataset: str = DEFAULT_DATASET,
    splits: tuple[str, ...] = SPLITS,
    workers: int = 16,
    limit_per_split: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    split_summaries: dict[str, Any] = {}
    download_jobs: list[tuple[str, Path]] = []

    for split in splits:
        ds = load_dataset(dataset, split=split)
        rows = [dict(ds[i]) for i in range(len(ds))]
        if limit_per_split:
            rows = rows[:limit_per_split]

        jsonl_path = data_dir / f"{split}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for idx, row in enumerate(rows):
                row["_split"] = split
                row["_index"] = idx
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

                urls = image_urls_from_row(row, include_patch_assets=False)
                local_paths = []
                for image_idx, url in enumerate(urls):
                    path = image_path_for(data_dir, split, row["instance_id"], image_idx, url)
                    local_paths.append(str(path))
                    if overwrite or not path.exists():
                        download_jobs.append((url, path))

                manifest_rows.append(
                    {
                        "split": split,
                        "index": idx,
                        "instance_id": row["instance_id"],
                        "repo": row.get("repo", ""),
                        "base_commit": row.get("base_commit", ""),
                        "version": row.get("version", ""),
                        "image_urls": urls,
                        "image_paths": local_paths,
                        "problem_chars": len(row.get("problem_statement", "") or ""),
                    }
                )

        split_summaries[split] = {
            "rows": len(rows),
            "jsonl": str(jsonl_path),
            "problem_statement_images": sum(len(image_urls_from_row(row, include_patch_assets=False)) for row in rows),
        }

    if download_jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(download_image, url, path): (url, path) for url, path in download_jobs}
            for future in tqdm(as_completed(futures), total=len(futures), desc="download swebench-mm images"):
                url, path = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    failure_path = path.with_suffix(path.suffix + ".error.txt")
                    failure_path.parent.mkdir(parents=True, exist_ok=True)
                    failure_path.write_text(f"{url}\n{sanitize_error(exc)}\n", encoding="utf-8")

    manifest_path = data_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "dataset": dataset,
        "data_dir": str(data_dir),
        "manifest": str(manifest_path),
        "splits": split_summaries,
        "total_rows": len(manifest_rows),
        "total_problem_statement_images": sum(len(row["image_urls"]) for row in manifest_rows),
        "download_jobs": len(download_jobs),
        "downloaded_images": count_existing_images(manifest_rows),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (data_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_swebench_multimodal_vanilla(config: SweMMRunConfig) -> dict[str, Any]:
    rows = load_prepared_rows(config.data_dir, config.dataset, config.split)
    if config.limit:
        rows = rows[: config.limit]

    config.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = config.output_dir / "predictions.jsonl"
    predictions_json_path = config.output_dir / "predictions.json"
    trace_path = config.output_dir / "traces.jsonl"
    summary_path = config.output_dir / "summary.csv"
    status_path = config.output_dir / "official_eval_status.json"

    existing: dict[str, dict[str, Any]] = {}
    if predictions_path.exists() and not config.overwrite:
        for line in predictions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            existing[record["instance_id"]] = record

    client = build_openai_client()
    records: list[dict[str, str]] = []
    trace_records: list[dict[str, Any]] = []

    def run_one(row: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
        if row["instance_id"] in existing:
            prediction = existing[row["instance_id"]]
            return prediction, {
                "instance_id": row["instance_id"],
                "split": row["_split"],
                "index": row["_index"],
                "status": "skipped_existing",
                "model": prediction.get("model_name_or_path", config.model),
                "patch_chars": len(prediction.get("model_patch", "")),
            }
        try:
            prompt = build_prompt(row, config)
            image_urls = local_image_data_urls(row, config.data_dir, config.max_images)
            raw = call_multimodal_model(client, config, prompt, image_urls)
            patch = extract_diff(raw)
            status = "ok"
            error = ""
        except Exception as exc:
            raw = ""
            patch = ""
            status = "model_error"
            error = sanitize_error(exc)

        prediction = {
            "instance_id": row["instance_id"],
            "model_name_or_path": f"agent-banana-vanilla::{config.model}",
            "model_patch": patch,
        }
        trace = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "instance_id": row["instance_id"],
            "split": row["_split"],
            "index": row["_index"],
            "repo": row.get("repo", ""),
            "model": config.model,
            "status": status,
            "error": error,
            "image_count": len(local_image_paths(row, config.data_dir)),
            "used_image_count": min(len(local_image_paths(row, config.data_dir)), config.max_images),
            "raw_chars": len(raw),
            "patch_chars": len(patch),
            "changed_files": sorted(parse_changed_files(patch)),
        }
        return prediction, trace

    with ThreadPoolExecutor(max_workers=max(1, config.workers)) as pool:
        futures = [pool.submit(run_one, row) for row in rows]
        for future in tqdm(as_completed(futures), total=len(futures), desc="swebench-mm vanilla"):
            prediction, trace = future.result()
            records.append(prediction)
            trace_records.append(trace)

    index = {row["instance_id"]: i for i, row in enumerate(rows)}
    records.sort(key=lambda record: index[record["instance_id"]])
    trace_records.sort(key=lambda record: index[record["instance_id"]])

    with predictions_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    predictions_json_path.write_text(
        json.dumps(
            {
                record["instance_id"]: {
                    "model_name_or_path": record["model_name_or_path"],
                    "model_patch": record["model_patch"],
                }
                for record in records
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with trace_path.open("w", encoding="utf-8") as handle:
        for record in trace_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary_rows = summarize_predictions(rows, records, trace_records)
    write_csv(summary_path, summary_rows)
    aggregate = aggregate_prediction_summary(summary_rows, trace_records)
    aggregate["predictions_path"] = str(predictions_path)
    aggregate["predictions_json_path"] = str(predictions_json_path)
    aggregate["trace_path"] = str(trace_path)
    aggregate["summary_path"] = str(summary_path)
    aggregate["official_eval_status"] = check_official_eval_status()
    status_path.write_text(json.dumps(aggregate["official_eval_status"], indent=2, ensure_ascii=False), encoding="utf-8")

    aggregate_path = config.output_dir / "aggregate.json"
    aggregate_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(config.output_dir / "SWE_BENCH_MULTIMODAL_VANILLA.md", aggregate)
    return aggregate


def image_urls_from_row(row: dict[str, Any], include_patch_assets: bool = False) -> list[str]:
    urls: list[str] = []
    try:
        assets = json.loads(row.get("image_assets") or "{}")
    except Exception:
        assets = {}
    keys = ["problem_statement"]
    if include_patch_assets:
        keys.extend(["patch", "test_patch"])
    for key in keys:
        for item in assets.get(key) or []:
            if isinstance(item, str):
                urls.append(item)
            elif isinstance(item, dict):
                url = item.get("url")
                if isinstance(url, str):
                    urls.append(url)
    urls.extend(re.findall(r"https?://[^\s)>\"]+\.(?:png|jpg|jpeg|gif|webp)", row.get("problem_statement", ""), flags=re.I))
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        if url and url not in seen:
            seen.add(url)
            out.append(url)
    return out


def image_path_for(data_dir: Path, split: str, instance_id: str, image_idx: int, url: str) -> Path:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        suffix = ".png"
    return data_dir / "images" / split / safe_instance_id(instance_id) / f"{image_idx:02d}{suffix}"


def download_image(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    path.write_bytes(response.content)


def count_existing_images(manifest_rows: list[dict[str, Any]]) -> int:
    count = 0
    for row in manifest_rows:
        for path in row.get("image_paths", []):
            if Path(path).exists():
                count += 1
    return count


def safe_instance_id(instance_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", instance_id)


def load_prepared_rows(data_dir: Path, dataset: str, split: str) -> list[dict[str, Any]]:
    splits = SPLITS if split == "all" else (split,)
    rows: list[dict[str, Any]] = []
    for split_name in splits:
        jsonl_path = data_dir / f"{split_name}.jsonl"
        if jsonl_path.exists():
            split_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            ds = load_dataset(dataset, split=split_name)
            split_rows = [dict(ds[i]) for i in range(len(ds))]
        for idx, row in enumerate(split_rows):
            row.setdefault("_split", split_name)
            row.setdefault("_index", idx)
            rows.append(row)
    return rows


def build_prompt(row: dict[str, Any], config: SweMMRunConfig) -> str:
    sections = [
        f"Instance: {row['instance_id']}",
        f"Repository: {row.get('repo', '')}",
        f"Base commit: {row.get('base_commit', '')}",
        f"Version: {row.get('version', '')}",
        "",
        "Problem statement:",
        truncate_text(row.get("problem_statement") or "", config.max_prompt_chars),
    ]
    if config.include_hints and row.get("hints_text"):
        sections.extend(["", "Hints text:", truncate_text(row.get("hints_text") or "", 4000)])
    sections.extend(
        [
            "",
            "Vanilla Agent Banana context fold:",
            "- Image context: attached screenshots or visual issue assets from the problem statement.",
            "- Tool context: unavailable; do not assume shell, tests, repository grep, or browser execution.",
            "- Action context: produce the smallest source patch you can infer from the visible issue.",
            "",
            "Return only a unified git diff with repo-relative paths.",
        ]
    )
    return "\n".join(sections)


def truncate_text(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def build_openai_client() -> OpenAI:
    api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("NVIDIA_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    kwargs: dict[str, Any] = {"timeout": 180.0}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def local_image_paths(row: dict[str, Any], data_dir: Path) -> list[Path]:
    urls = image_urls_from_row(row, include_patch_assets=False)
    paths = [image_path_for(data_dir, row["_split"], row["instance_id"], idx, url) for idx, url in enumerate(urls)]
    return [path for path in paths if path.exists() and is_supported_image_file(path)]


def local_image_data_urls(row: dict[str, Any], data_dir: Path, max_images: int) -> list[str]:
    out: list[str] = []
    for path in local_image_paths(row, data_dir)[:max_images]:
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        out.append(f"data:{mime};base64,{encoded}")
    return out


def is_supported_image_file(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def call_multimodal_model(client: OpenAI, config: SweMMRunConfig, prompt: str, image_urls: list[str]) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image_url in image_urls:
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }
    if "gpt-5" in config.model.lower():
        kwargs["max_completion_tokens"] = config.max_output_tokens
    else:
        kwargs["max_tokens"] = config.max_output_tokens
        if config.temperature is not None:
            kwargs["temperature"] = config.temperature
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def extract_diff(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    fence = re.search(r"```(?:diff|patch)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    match = re.search(r"diff --git a/.*", text, re.S)
    if match:
        return match.group(0).strip() + "\n"
    if re.search(r"^---\s+a/", text, re.M) and re.search(r"^\+\+\+\s+b/", text, re.M):
        return text.strip() + "\n"
    return ""


def parse_changed_files(patch: str) -> set[str]:
    files: set[str] = set()
    for line in patch.splitlines():
        match = re.match(r"diff --git a/(.*?) b/(.*)$", line)
        if match:
            files.add(match.group(2))
            continue
        match = re.match(r"\+\+\+ b/(.*)$", line)
        if match:
            files.add(match.group(1))
    return {file for file in files if file and file != "/dev/null"}


def summarize_predictions(
    rows: list[dict[str, Any]],
    predictions: list[dict[str, str]],
    traces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pred_by_id = {record["instance_id"]: record for record in predictions}
    trace_by_id = {record["instance_id"]: record for record in traces}
    summary_rows: list[dict[str, Any]] = []
    for row in rows:
        instance_id = row["instance_id"]
        patch = pred_by_id.get(instance_id, {}).get("model_patch", "")
        gold_patch = row.get("patch") or ""
        model_files = parse_changed_files(patch)
        gold_files = parse_changed_files(gold_patch)
        overlap = model_files & gold_files
        precision = len(overlap) / len(model_files) if model_files else 0.0
        recall = len(overlap) / len(gold_files) if gold_files else 0.0
        summary_rows.append(
            {
                "split": row["_split"],
                "index": row["_index"],
                "instance_id": instance_id,
                "repo": row.get("repo", ""),
                "status": trace_by_id.get(instance_id, {}).get("status", "missing"),
                "patch_chars": len(patch),
                "nonempty_patch": bool(patch.strip()),
                "parseable_diff": bool(model_files),
                "model_file_count": len(model_files),
                "gold_file_count": len(gold_files),
                "file_overlap_count": len(overlap),
                "file_precision": precision,
                "file_recall": recall,
                "exact_gold_file_set": bool(gold_files) and model_files == gold_files,
                "model_files": ";".join(sorted(model_files)),
                "gold_files": ";".join(sorted(gold_files)),
            }
        )
    return summary_rows


def aggregate_prediction_summary(rows: list[dict[str, Any]], traces: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    aggregate: dict[str, Any] = {
        "task": "SWE-bench Multimodal",
        "run_name": "Agent Banana vanilla",
        "n_instances": len(rows),
        "model_errors": sum(1 for trace in traces if trace.get("status") == "model_error"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "splits": {},
    }
    for split, split_rows in sorted(by_split.items()):
        aggregate["splits"][split] = aggregate_rows(split_rows)
    aggregate["overall"] = aggregate_rows(rows)
    return aggregate


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    gold_rows = [row for row in rows if int(row["gold_file_count"]) > 0]
    return {
        "n": len(rows),
        "gold_available": len(gold_rows),
        "nonempty_patch": sum(int(row["nonempty_patch"]) for row in rows),
        "parseable_diff": sum(int(row["parseable_diff"]) for row in rows),
        "exact_gold_file_set": sum(int(row["exact_gold_file_set"]) for row in gold_rows),
        "mean_file_precision": mean(row["file_precision"] for row in gold_rows) if gold_rows else None,
        "mean_file_recall": mean(row["file_recall"] for row in gold_rows) if gold_rows else None,
        "mean_patch_chars": mean(row["patch_chars"] for row in rows),
    }


def mean(values: Any) -> float:
    vals = [float(value) for value in values]
    return sum(vals) / len(vals) if vals else 0.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def check_official_eval_status() -> dict[str, Any]:
    sb_cli = shutil.which("sb-cli")
    docker = shutil.which("docker")
    return {
        "sb_cli": sb_cli,
        "docker": docker,
        "swebench_api_key_set": bool(os.environ.get("SWEBENCH_API_KEY")),
        "can_run_remote_submission": bool(sb_cli and os.environ.get("SWEBENCH_API_KEY")),
        "can_run_local_docker_eval": bool(docker),
        "note": "SWE-bench Multimodal official resolved@1 requires sb-cli/API submission or a working Docker harness.",
    }


def write_markdown_report(path: Path, aggregate: dict[str, Any]) -> None:
    lines = [
        "# SWE-bench Multimodal Vanilla Agent Banana",
        "",
        f"- Instances: {aggregate['n_instances']}",
        f"- Model errors: {aggregate['model_errors']}",
        f"- Predictions: `{aggregate['predictions_path']}`",
        f"- sb-cli JSON predictions: `{aggregate['predictions_json_path']}`",
        f"- Summary CSV: `{aggregate['summary_path']}`",
        "",
        "| Split | N | Gold available | Non-empty patches | Parseable diffs | Exact gold file set | Mean file precision | Mean file recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, stats in aggregate["splits"].items():
        lines.append(
            f"| {split} | {stats['n']} | {stats.get('gold_available', 0)} | {stats['nonempty_patch']} | {stats['parseable_diff']} | "
            f"{stats['exact_gold_file_set']} | {format_optional(stats['mean_file_precision'])} | {format_optional(stats['mean_file_recall'])} |"
        )
    stats = aggregate["overall"]
    lines.append(
        f"| overall | {stats['n']} | {stats.get('gold_available', 0)} | {stats['nonempty_patch']} | {stats['parseable_diff']} | "
        f"{stats['exact_gold_file_set']} | {format_optional(stats['mean_file_precision'])} | {format_optional(stats['mean_file_recall'])} |"
    )
    lines.extend(
        [
            "",
            "Official resolved@1 is not computed in this report unless `sb-cli` plus `SWEBENCH_API_KEY`, or a working Docker evaluation harness, is available.",
            "The proxy columns only measure patch-shape and gold changed-file overlap on rows where a gold source patch is available; they are not official SWE-bench scores.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def sanitize_error(error: Exception) -> str:
    text = f"{type(error).__name__}: {error}"
    text = re.sub(r"sk-[A-Za-z0-9_*\-]{8,}", "sk-***", text)
    return text[:2000]
