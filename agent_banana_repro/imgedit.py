from __future__ import annotations

import base64
import csv
import json
import os
import re
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

from .image_tools import _extract_first_image_b64, _image_to_data_url


DEFAULT_IMGEDIT_REPO = Path("/home/ligengz/workspace/data/ImgEdit")
DEFAULT_BENCHMARK_TAR = Path("/home/ligengz/workspace/data/Heuristic_learning/HL/HL-agentbanana-imgedit/data/Benchmark.tar")
PAPER_IMGEDIT_AGENT_BANANA = {"add": 4.58, "adjust": 4.59, "replace": 4.62, "remove": 4.60}
PAPER_TYPES = ("add", "adjust", "replace", "remove")


@dataclass(frozen=True)
class ImgEditTask:
    key: str
    image_id: str
    prompt: str
    edit_type: str
    image_path: Path


def prepare_imgedit(data_dir: Path, imgedit_repo: Path = DEFAULT_IMGEDIT_REPO, benchmark_tar: Path = DEFAULT_BENCHMARK_TAR) -> dict[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    benchmark_root = data_dir / "Benchmark"
    if not benchmark_root.exists():
        if not benchmark_tar.exists():
            try:
                from huggingface_hub import hf_hub_download

                benchmark_tar = Path(
                    hf_hub_download(
                        repo_id="sysuyy/ImgEdit",
                        repo_type="dataset",
                        filename="Benchmark.tar",
                        local_dir=str(data_dir),
                    )
                )
            except Exception as exc:
                raise RuntimeError("Could not find or download ImgEdit Benchmark.tar") from exc
        with tarfile.open(benchmark_tar) as tar:
            tar.extractall(data_dir)

    basic_edit = data_dir / "basic_edit.json"
    prompts = data_dir / "prompts.json"
    shutil.copyfile(imgedit_repo / "Benchmark" / "Basic" / "basic_edit.json", basic_edit)
    shutil.copyfile(imgedit_repo / "Benchmark" / "Basic" / "prompts.json", prompts)
    return {
        "benchmark_root": str(benchmark_root),
        "origin_img_root": str(benchmark_root / "singleturn"),
        "basic_edit": str(basic_edit),
        "prompts_json": str(prompts),
    }


def load_basic_tasks(
    basic_edit: Path,
    origin_img_root: Path,
    edit_types: set[str] | None = None,
    limit: int | None = None,
    limit_per_type: int | None = None,
    offset: int = 0,
) -> list[ImgEditTask]:
    data = json.loads(basic_edit.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    tasks: list[ImgEditTask] = []
    skipped = 0
    for key, item in data.items():
        edit_type = item.get("edit_type", "unknown")
        if edit_types and edit_type not in edit_types:
            continue
        if skipped < offset:
            skipped += 1
            continue
        if limit_per_type is not None and counts.get(edit_type, 0) >= limit_per_type:
            continue
        image_path = origin_img_root / item["id"]
        if not image_path.exists():
            continue
        tasks.append(
            ImgEditTask(
                key=str(key),
                image_id=item["id"],
                prompt=item["prompt"],
                edit_type=edit_type,
                image_path=image_path,
            )
        )
        counts[edit_type] = counts.get(edit_type, 0) + 1
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


class NvidiaImgEditAgent:
    def __init__(self, model: str = "gcp/google/gemini-3-pro-image-preview"):
        from openai import OpenAI

        api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing NVIDIA_API_KEY or OPENAI_API_KEY")
        base_url = os.environ.get("NVIDIA_IMAGE_BASE_URL") or os.environ.get("NVIDIA_BASE_URL") or "https://inference-api.nvidia.com"
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def edit(self, task: ImgEditTask, max_retries: int = 3) -> Image.Image:
        with Image.open(task.image_path) as image:
            image = image.convert("RGB")
            image_url = _image_to_data_url(image)
        prompt = (
            "You are the Executor in an Agent Banana style image-editing system. "
            "Apply the requested edit to the input image and return only the edited image. "
            "Keep unrelated regions unchanged and preserve the original image size/aspect ratio. "
            f"Edit type: {task.edit_type}. Instruction: {task.prompt}"
        )
        last_error: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": image_url}},
                            ],
                        }
                    ],
                    temperature=0.3,
                    max_tokens=768,
                    timeout=90,
                )
                image_b64 = _extract_first_image_b64(response.model_dump())
                if image_b64 is None:
                    raise RuntimeError("No image payload in NVIDIA Gemini response")
                return Image.open(__import__("io").BytesIO(base64.b64decode(image_b64))).convert("RGB")
            except Exception as exc:
                last_error = exc
                time.sleep(min(30, 2**attempt))
        raise RuntimeError(f"Image edit failed for {task.key}: {last_error}") from last_error


def generate_basic_images(
    tasks: list[ImgEditTask],
    output_dir: Path,
    model: str,
    workers: int = 4,
    overwrite: bool = False,
    max_retries: int = 3,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "generation_manifest.jsonl"
    errors: dict[str, str] = {}
    done = 0

    def run_one(task: ImgEditTask) -> dict[str, Any]:
        out_path = output_dir / f"{task.key}.png"
        if out_path.exists() and not overwrite:
            return {"key": task.key, "status": "skipped", "path": str(out_path), "edit_type": task.edit_type}
        agent = NvidiaImgEditAgent(model=model)
        image = agent.edit(task, max_retries=max_retries)
        image.save(out_path)
        return {"key": task.key, "status": "ok", "path": str(out_path), "edit_type": task.edit_type}

    with manifest_path.open("a", encoding="utf-8") as manifest:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_one, task): task for task in tasks}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generating ImgEdit"):
                task = futures[future]
                try:
                    row = future.result()
                    if row["status"] in {"ok", "skipped"}:
                        done += 1
                except Exception as exc:
                    row = {"key": task.key, "status": "error", "edit_type": task.edit_type, "error": repr(exc)}
                    errors[task.key] = repr(exc)
                manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
                manifest.flush()
    return {"n_tasks": len(tasks), "n_done": done, "n_errors": len(errors), "errors": errors, "manifest": str(manifest_path)}


class OpenAICompatibleJudge:
    def __init__(self, model: str):
        from openai import OpenAI

        api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing NVIDIA_API_KEY or OPENAI_API_KEY")
        base_url = os.environ.get("NVIDIA_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://inference-api.nvidia.com/v1"
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def score(self, task: ImgEditTask, edited_path: Path, prompts: dict[str, str], max_retries: int = 3) -> str:
        prompt = prompts[task.edit_type].replace("<edit_prompt>", task.prompt)
        original_url = "data:image/png;base64," + base64.b64encode(task.image_path.read_bytes()).decode("utf-8")
        edited_url = "data:image/png;base64," + base64.b64encode(edited_path.read_bytes()).decode("utf-8")
        last_error: Exception | None = None
        for attempt in range(max_retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": original_url}},
                                {"type": "image_url", "image_url": {"url": edited_url}},
                            ],
                        }
                    ],
                }
                if "gpt-5" in self.model.lower():
                    kwargs["max_completion_tokens"] = 1024
                else:
                    kwargs["max_tokens"] = 1024
                    kwargs["temperature"] = 0.0
                kwargs["timeout"] = 90
                response = self.client.chat.completions.create(**kwargs)
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                time.sleep(min(30, 2**attempt))
        raise RuntimeError(f"Judge failed for {task.key}: {last_error}") from last_error


def evaluate_basic_images(
    tasks: list[ImgEditTask],
    result_img_folder: Path,
    prompts_json: Path,
    output_dir: Path,
    judge_model: str,
    workers: int = 8,
    overwrite: bool = False,
    max_retries: int = 3,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
    raw_path = output_dir / "judge_raw.json"
    average_path = output_dir / "average_score.json"
    typescore_path = output_dir / "typescore.json"
    summary_path = output_dir / "summary.csv"
    raw: dict[str, str] = {}
    if raw_path.exists() and not overwrite:
        raw = json.loads(raw_path.read_text(encoding="utf-8"))

    judge = OpenAICompatibleJudge(judge_model)
    pending = [task for task in tasks if overwrite or task.key not in raw]

    def run_one(task: ImgEditTask) -> tuple[str, str]:
        edited_path = result_img_folder / f"{task.key}.png"
        if not edited_path.exists():
            raise FileNotFoundError(str(edited_path))
        return task.key, judge.score(task, edited_path, prompts, max_retries=max_retries)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, task): task for task in pending}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Judging ImgEdit"):
            task = futures[future]
            try:
                key, value = future.result()
                raw[key] = value
            except Exception as exc:
                raw[task.key] = f"ERROR: {exc!r}"
            raw_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")

    averages = {key: score for key, value in raw.items() if (score := extract_average_score(value)) is not None}
    average_path.write_text(json.dumps(averages, indent=2), encoding="utf-8")
    type_scores = compute_type_scores(averages, {task.key: task for task in tasks})
    typescore_path.write_text(json.dumps(type_scores, indent=2), encoding="utf-8")
    write_type_summary(summary_path, type_scores)
    return {
        "n_tasks": len(tasks),
        "n_judged": len(raw),
        "n_scored": len(averages),
        "type_scores": type_scores,
        "raw_path": str(raw_path),
        "average_path": str(average_path),
        "typescore_path": str(typescore_path),
        "summary_path": str(summary_path),
    }


def compare_imgedit_with_paper(typescore_json: Path, output_dir: Path) -> dict[str, Any]:
    local = json.loads(typescore_json.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for edit_type in PAPER_TYPES:
        local_value = local.get(edit_type)
        paper_value = PAPER_IMGEDIT_AGENT_BANANA[edit_type]
        rows.append(
            {
                "edit_type": edit_type,
                "paper_agent_banana": paper_value,
                "local": local_value,
                "delta_local_minus_paper": None if local_value is None else local_value - paper_value,
            }
        )
    csv_path = output_dir / "imgedit_paper_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    md_path = output_dir / "IMGEDIT_PAPER_COMPARISON.md"
    md_path.write_text(_imgedit_markdown(rows, typescore_json), encoding="utf-8")
    return {"csv_path": str(csv_path), "markdown_path": str(md_path), "rows": rows}


def extract_average_score(entry: str) -> float | None:
    if not isinstance(entry, str) or entry.startswith("ERROR:"):
        return None
    scores = []
    for line in entry.splitlines():
        match = re.search(r":\s*([1-5])(?:\D|$)", line.strip())
        if match and any(label in line.lower() for label in ["prompt", "compliance", "visual", "fidelity", "style", "content", "rendering", "seamlessness", "quality", "preservation"]):
            scores.append(int(match.group(1)))
    if not scores:
        nums = [int(x) for x in re.findall(r"\b([1-5])\b", entry)]
        scores = nums[-3:] if len(nums) >= 3 else nums
    if not scores:
        return None
    return round(sum(scores) / len(scores), 2)


def compute_type_scores(averages: dict[str, float], tasks_by_key: dict[str, ImgEditTask]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for key, score in averages.items():
        task = tasks_by_key.get(key)
        if not task:
            continue
        grouped.setdefault(task.edit_type, []).append(score)
    return {edit_type: round(sum(scores) / len(scores), 2) for edit_type, scores in grouped.items() if scores}


def write_type_summary(path: Path, type_scores: dict[str, float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["edit_type", "score"])
        writer.writeheader()
        for edit_type, score in sorted(type_scores.items()):
            writer.writerow({"edit_type": edit_type, "score": score})


def _imgedit_markdown(rows: list[dict[str, Any]], typescore_json: Path) -> str:
    lines = [
        "# ImgEdit Paper Comparison",
        "",
        f"Local type scores: `{typescore_json}`",
        "",
        "| Edit type | Paper Agent Banana | Local | Delta |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        local = row["local"]
        delta = row["delta_local_minus_paper"]
        lines.append(f"| {row['edit_type']} | {row['paper_agent_banana']:.2f} | {_fmt(local)} | {_fmt(delta)} |")
    return "\n".join(lines) + "\n"


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)
