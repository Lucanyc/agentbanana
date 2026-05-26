from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .benchmark import attempt_official_download, create_smoke_hdd
from .imgedit import (
    PAPER_TYPES,
    compare_imgedit_with_paper,
    evaluate_basic_images,
    generate_basic_images,
    load_basic_tasks,
    prepare_imgedit,
)
from .paper_results import compare_with_paper
from .probes import probe_gemini_image
from .runner import RunConfig, run_benchmark
from .swebench_multimodal import (
    DEFAULT_DATASET as DEFAULT_SWEBENCH_MM_DATASET,
    DEFAULT_MODEL as DEFAULT_SWEBENCH_MM_MODEL,
    SweMMRunConfig,
    prepare_swebench_multimodal,
    run_swebench_multimodal_vanilla,
)
from .vision_banana_eval import (
    DenseRunConfig,
    check_vision_banana_data,
    compare_vision_banana_paper,
    run_dense_vision_task,
)


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Banana reproduction scaffold")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download-hdd-bench", help="Try to download official HDD-Bench, or create smoke data.")
    dl.add_argument("--hf-repo", default=None, help="Official HF dataset id once released, e.g. org/HDD-Bench.")
    dl.add_argument("--create-smoke", action="store_true", help="Create a small compatible synthetic benchmark.")

    run = sub.add_parser("run-hdd-bench", help="Run Agent Banana-style benchmark.")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "hdd_smoke")
    run.add_argument("--planner-provider", default="oracle", choices=["oracle", "rule", "openai"])
    run.add_argument("--planner-model", default=os.environ.get("NVIDIA_MODEL") or os.environ.get("AMPLIFIER_MODEL", "gpt-5-mini"))
    run.add_argument("--editor-provider", default="local", choices=["local", "gemini", "nanobanana", "openai", "nvidia"])
    run.add_argument("--editor-model", default=None)
    run.add_argument("--limit", type=int, default=None)

    cmp_parser = sub.add_parser("compare-paper", help="Compare a local aggregate.json with the paper's reported Table 2 values.")
    cmp_parser.add_argument("--aggregate", type=Path, required=True)
    cmp_parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "paper_comparison")
    cmp_parser.add_argument("--local-name", default="Local reimplementation")

    probe = sub.add_parser("probe-nanobanana", help="Probe Gemini/Nano Banana Pro image editing availability.")
    probe.add_argument("--model", default="gemini-3-pro-image-preview")
    probe.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "nanobanana_probe")

    prep_imgedit = sub.add_parser("prepare-imgedit", help="Prepare public ImgEdit Benchmark files.")
    prep_imgedit.add_argument("--data-dir", type=Path, default=ROOT / "data" / "imgedit")

    gen_imgedit = sub.add_parser("generate-imgedit-basic", help="Generate edited images for ImgEdit Basic.")
    gen_imgedit.add_argument("--data-dir", type=Path, default=ROOT / "data" / "imgedit")
    gen_imgedit.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "imgedit_basic_nvidia" / "edited_images")
    gen_imgedit.add_argument("--types", default=",".join(PAPER_TYPES))
    gen_imgedit.add_argument("--limit", type=int, default=None)
    gen_imgedit.add_argument("--limit-per-type", type=int, default=None)
    gen_imgedit.add_argument("--workers", type=int, default=4)
    gen_imgedit.add_argument("--model", default=os.environ.get("NVIDIA_IMAGE_MODEL", "gcp/google/gemini-3-pro-image-preview"))
    gen_imgedit.add_argument("--overwrite", action="store_true")

    eval_imgedit = sub.add_parser("eval-imgedit-basic", help="Evaluate ImgEdit Basic outputs with official prompt templates.")
    eval_imgedit.add_argument("--data-dir", type=Path, default=ROOT / "data" / "imgedit")
    eval_imgedit.add_argument("--result-img-folder", type=Path, default=ROOT / "runs" / "imgedit_basic_nvidia" / "edited_images")
    eval_imgedit.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "imgedit_basic_nvidia" / "eval")
    eval_imgedit.add_argument("--types", default=",".join(PAPER_TYPES))
    eval_imgedit.add_argument("--limit", type=int, default=None)
    eval_imgedit.add_argument("--limit-per-type", type=int, default=None)
    eval_imgedit.add_argument("--workers", type=int, default=8)
    eval_imgedit.add_argument("--judge-model", default=os.environ.get("NVIDIA_JUDGE_MODEL") or os.environ.get("NVIDIA_MODEL") or "openai/openai/gpt-5.4")
    eval_imgedit.add_argument("--overwrite", action="store_true")

    cmp_imgedit = sub.add_parser("compare-imgedit-paper", help="Compare ImgEdit type scores with Agent Banana paper Table 2.")
    cmp_imgedit.add_argument("--typescore-json", type=Path, required=True)
    cmp_imgedit.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "imgedit_basic_nvidia" / "paper_comparison")

    vb_status = sub.add_parser("check-vision-banana-data", help="Check local availability for Vision Banana paper datasets.")
    vb_status.add_argument("--data-root", type=Path, default=ROOT)
    vb_status.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "vision_banana_data_status")

    vb_eval = sub.add_parser("run-vision-banana-task", help="Run Agent Banana vanilla executor on a Vision Banana-style dense vision task.")
    vb_eval.add_argument(
        "--task",
        required=True,
        choices=[
            "cityscapes",
            "reasonseg",
            "refcocog",
            "nyuv2-depth",
            "nyuv2-normals",
            "diode-indoor-depth",
            "diode-outdoor-depth",
        ],
    )
    vb_eval.add_argument("--data-dir", type=Path, required=True)
    vb_eval.add_argument("--output-dir", type=Path, required=True)
    vb_eval.add_argument("--model", default=os.environ.get("NVIDIA_IMAGE_MODEL", "gcp/google/gemini-3-pro-image-preview"))
    vb_eval.add_argument("--limit", type=int, default=None)
    vb_eval.add_argument("--workers", type=int, default=1)
    vb_eval.add_argument("--overwrite", action="store_true")

    vb_cmp = sub.add_parser("compare-vision-banana-paper", help="Compare dense-vision results with Vision Banana paper values.")
    vb_cmp.add_argument("--results-json", type=Path, required=True)
    vb_cmp.add_argument("--output-dir", type=Path, required=True)

    swe_prep = sub.add_parser("prepare-swebench-mm", help="Download SWE-bench Multimodal rows and issue images.")
    swe_prep.add_argument("--data-dir", type=Path, default=ROOT / "data" / "swebench_multimodal")
    swe_prep.add_argument("--dataset", default=DEFAULT_SWEBENCH_MM_DATASET)
    swe_prep.add_argument("--splits", default="dev,test")
    swe_prep.add_argument("--workers", type=int, default=16)
    swe_prep.add_argument("--limit-per-split", type=int, default=None)
    swe_prep.add_argument("--overwrite", action="store_true")

    swe_run = sub.add_parser("run-swebench-mm-vanilla", help="Run vanilla Agent Banana prompting on SWE-bench Multimodal.")
    swe_run.add_argument("--data-dir", type=Path, default=ROOT / "data" / "swebench_multimodal")
    swe_run.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "swebench_multimodal_vanilla")
    swe_run.add_argument("--dataset", default=DEFAULT_SWEBENCH_MM_DATASET)
    swe_run.add_argument("--split", default="all", choices=["dev", "test", "all"])
    swe_run.add_argument("--model", default=os.environ.get("NVIDIA_MODEL") or os.environ.get("AMPLIFIER_MODEL") or DEFAULT_SWEBENCH_MM_MODEL)
    swe_run.add_argument("--limit", type=int, default=None)
    swe_run.add_argument("--workers", type=int, default=1)
    swe_run.add_argument("--max-images", type=int, default=3)
    swe_run.add_argument("--max-prompt-chars", type=int, default=12000)
    swe_run.add_argument("--max-output-tokens", type=int, default=6000)
    swe_run.add_argument("--temperature", type=float, default=None)
    swe_run.add_argument("--include-hints", action="store_true")
    swe_run.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    if args.cmd == "download-hdd-bench":
        status = attempt_official_download(ROOT, args.hf_repo)
        if args.create_smoke or not status.get("downloaded"):
            manifest = create_smoke_hdd(ROOT)
            status["smoke_manifest"] = str(manifest)
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return
    if args.cmd == "run-hdd-bench":
        result = run_benchmark(
            RunConfig(
                manifest=args.manifest,
                output_dir=args.output_dir,
                planner_provider=args.planner_provider,
                planner_model=args.planner_model,
                editor_provider=args.editor_provider,
                editor_model=args.editor_model,
                limit=args.limit,
            )
        )
        print(json.dumps(result["aggregate"], indent=2))
        return
    if args.cmd == "compare-paper":
        result = compare_with_paper(args.aggregate, args.output_dir, args.local_name)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
        return
    if args.cmd == "probe-nanobanana":
        result = probe_gemini_image(args.output_dir, args.model)
        print(json.dumps(result, indent=2))
        return
    if args.cmd == "prepare-imgedit":
        print(json.dumps(prepare_imgedit(args.data_dir), indent=2))
        return
    if args.cmd == "generate-imgedit-basic":
        info = prepare_imgedit(args.data_dir)
        tasks = load_basic_tasks(
            Path(info["basic_edit"]),
            Path(info["origin_img_root"]),
            edit_types=_parse_types(args.types),
            limit=args.limit,
            limit_per_type=args.limit_per_type,
        )
        result = generate_basic_images(tasks, args.output_dir, args.model, workers=args.workers, overwrite=args.overwrite)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.cmd == "eval-imgedit-basic":
        info = prepare_imgedit(args.data_dir)
        tasks = load_basic_tasks(
            Path(info["basic_edit"]),
            Path(info["origin_img_root"]),
            edit_types=_parse_types(args.types),
            limit=args.limit,
            limit_per_type=args.limit_per_type,
        )
        result = evaluate_basic_images(
            tasks,
            args.result_img_folder,
            Path(info["prompts_json"]),
            args.output_dir,
            args.judge_model,
            workers=args.workers,
            overwrite=args.overwrite,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.cmd == "compare-imgedit-paper":
        result = compare_imgedit_with_paper(args.typescore_json, args.output_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
        return
    if args.cmd == "check-vision-banana-data":
        result = check_vision_banana_data(args.data_root, args.output_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.cmd == "run-vision-banana-task":
        result = run_dense_vision_task(
            DenseRunConfig(
                task=args.task,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                model=args.model,
                limit=args.limit,
                workers=args.workers,
                overwrite=args.overwrite,
            )
        )
        print(json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, indent=2, ensure_ascii=False))
        return
    if args.cmd == "compare-vision-banana-paper":
        result = compare_vision_banana_paper(args.results_json, args.output_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2, ensure_ascii=False))
        return
    if args.cmd == "prepare-swebench-mm":
        splits = tuple(part.strip() for part in args.splits.split(",") if part.strip())
        result = prepare_swebench_multimodal(
            args.data_dir,
            dataset=args.dataset,
            splits=splits,
            workers=args.workers,
            limit_per_split=args.limit_per_split,
            overwrite=args.overwrite,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.cmd == "run-swebench-mm-vanilla":
        result = run_swebench_multimodal_vanilla(
            SweMMRunConfig(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                dataset=args.dataset,
                split=args.split,
                model=args.model,
                limit=args.limit,
                workers=args.workers,
                max_images=args.max_images,
                max_prompt_chars=args.max_prompt_chars,
                max_output_tokens=args.max_output_tokens,
                temperature=args.temperature,
                overwrite=args.overwrite,
                include_hints=args.include_hints,
            )
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return


def _parse_types(value: str) -> set[str] | None:
    if not value or value.lower() in {"all", "*"}:
        return None
    return {part.strip() for part in value.split(",") if part.strip()}


if __name__ == "__main__":
    main()
