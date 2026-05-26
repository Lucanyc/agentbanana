from __future__ import annotations

import base64
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from .image_tools import _extract_first_image_b64, _image_to_data_url


PAPER_VISION_BANANA = {
    "cityscapes_miou": 0.699,
    "saco_gold_pmf1": 0.540,
    "refcocog_ciou": 0.738,
    "reasonseg_giou": 0.793,
    "depth_average_delta1_6": 0.882,
    "depth_nyu_delta1": 0.948,
    "depth_ibims1_delta1": 0.934,
    "depth_eth3d_delta1": 0.935,
    "depth_diode_indoor_delta1": 0.917,
    "depth_kitti_delta1": 0.915,
    "depth_nuscenes_delta1": 0.643,
    "normal_average_mean_4": 18.928,
    "normal_nyuv2_mean": 17.778,
    "normal_diode_indoor_mean": 13.818,
    "normal_scannet_mean": 15.052,
    "normal_vkitti_mean": 29.063,
    "genai_bench_win_rate_vs_nbp": 0.535,
    "imgedit_win_rate_vs_nbp": 0.478,
}


SUPPORTED_DENSE_TASKS = {
    "cityscapes": "Semantic segmentation on Cityscapes val, 19-class and 7-category.",
    "reasonseg": "ReasonSeg val binary reasoning segmentation.",
    "refcocog": "RefCOCOg val binary referring-expression segmentation.",
    "nyuv2-depth": "NYUv2 monocular depth, affine-aligned luminance decode.",
    "nyuv2-normals": "NYUv2 surface normals, RGB normal-map decode.",
    "diode-indoor-depth": "DIODE indoor monocular depth, affine-aligned luminance decode.",
    "diode-outdoor-depth": "DIODE outdoor monocular depth, affine-aligned luminance decode.",
}


DATASET_STATUS_ROWS = [
    ("GenAI-Bench", "text-to-image", "data/vision_banana/genai_bench", "downloaded from TIGER-Lab/GenAI-Bench; Vision Banana paper reports human pairwise win rate"),
    ("ImgEdit", "image editing", "data/imgedit", "available in this workspace"),
    ("Cityscapes", "semantic segmentation", "data/vision_banana/Cityscapes", "requires Cityscapes registration"),
    ("SA-Co/Gold", "instance segmentation", "data/vision_banana/SA-Co-Gold", "paper uses 500 random queries; public HF release is gated and does not bundle images in the JSON files"),
    ("RefCOCOg UMD val", "referring segmentation", "data/vision_banana/RefCOCOg", "downloaded from Zilun/RefCOCOg_val HF mirror"),
    ("ReasonSeg val", "reasoning segmentation", "data/vision_banana/ReasonSeg", "downloaded from Ricky06662/ReasonSeg_val HF mirror; paper pairs Vision Banana with Gemini 2.5 Pro reasoning"),
    ("NYUv2", "depth/normals", "data/vision_banana/nyuv2", "official NYUv2 depth is available; normals were computed from filled depth, not Ladicky/MarrRevisited GT"),
    ("iBims1", "depth", "data/vision_banana/iBims1", "not implemented in current vanilla harness"),
    ("ETH3D", "depth", "data/vision_banana/ETH3D", "not implemented in current vanilla harness"),
    ("DIODE", "depth/normals", "data/vision_banana/DIODE", "DIODE val can be downloaded from official S3"),
    ("KITTI", "depth", "data/vision_banana/KITTI", "requires KITTI raw/depth benchmark files"),
    ("nuScenes", "depth", "data/vision_banana/nuScenes", "requires nuScenes access/token and large download"),
    ("ScanNet", "normals", "data/vision_banana/ScanNet", "requires ScanNet terms/download"),
    ("Virtual KITTI 2", "normals", "data/vision_banana/VKitti", "not implemented in current vanilla harness"),
]


DEPTH_PROMPT = (
    "Convert this image into a grayscale depth map with smooth gradual transitions. "
    "Nearby objects appear bright, distant objects appear dark. Each pixel's brightness "
    "smoothly varies according to its distance from the camera. Remove all color and "
    "texture, keep only soft grayscale depth gradients. Return only the depth-map image."
)

NORMALS_PROMPT = (
    "Generate a surface normal estimation visualization of this image. Use the standard "
    "normal map color convention: surfaces facing left are pinkish-red, surfaces facing "
    "up are light green, surfaces facing the camera are light blue/purple. Produce a "
    "precise, per-pixel surface normal map. Return only the normal-map image."
)


CITYSCAPES_CLASSES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]
IGNORE = 255
CITYSCAPES_PALETTE = [
    ("red", (255, 0, 0)),
    ("yellow", (255, 255, 0)),
    ("orange", (255, 165, 0)),
    ("purple", (128, 0, 128)),
    ("brown", (139, 69, 19)),
    ("magenta", (255, 0, 255)),
    ("dark yellow", (200, 200, 0)),
    ("pink", (255, 192, 203)),
    ("green", (0, 255, 0)),
    ("light green", (144, 238, 144)),
    ("cyan", (0, 255, 255)),
    ("blue", (0, 0, 255)),
    ("dark blue", (0, 0, 128)),
    ("white", (255, 255, 255)),
    ("gray", (128, 128, 128)),
    ("dark green", (0, 128, 0)),
    ("dark red", (128, 0, 0)),
    ("light blue", (128, 128, 255)),
    ("light pink", (255, 182, 193)),
]
CAT7_NAMES = ["flat", "construction", "object", "nature", "sky", "human", "vehicle"]
TRAINID_TO_7CAT = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 5, 6, 6, 6, 6, 6, 6], dtype=np.int32)
CAT7_PALETTE = [
    ("red", (255, 0, 0)),
    ("orange", (255, 165, 0)),
    ("magenta", (255, 0, 255)),
    ("green", (0, 255, 0)),
    ("cyan", (0, 255, 255)),
    ("blue", (0, 0, 255)),
    ("yellow", (255, 255, 0)),
]
CAT7_GROUP_NAMES = {
    0: "roads and sidewalks",
    1: "buildings, walls, and fences",
    2: "poles and traffic signs",
    3: "trees and grass",
    4: "sky",
    5: "people",
    6: "vehicles",
}
LABEL_ID_TO_TRAIN_ID = np.array(
    [
        255,
        255,
        255,
        255,
        255,
        255,
        255,
        0,
        1,
        255,
        255,
        2,
        3,
        4,
        255,
        255,
        255,
        5,
        255,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        255,
        255,
        16,
        17,
        18,
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class DenseRunConfig:
    task: str
    data_dir: Path
    output_dir: Path
    model: str = "gcp/google/gemini-3-pro-image-preview"
    limit: int | None = None
    workers: int = 1
    overwrite: bool = False


class NvidiaDenseVisionAgent:
    """Agent Banana executor used as a vanilla image-to-image vision model."""

    def __init__(self, model: str):
        from openai import OpenAI

        api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing NVIDIA_API_KEY or OPENAI_API_KEY")
        base_url = os.environ.get("NVIDIA_IMAGE_BASE_URL") or os.environ.get("NVIDIA_BASE_URL") or "https://inference-api.nvidia.com"
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def generate(self, image: Image.Image, prompt: str, max_retries: int = 3) -> Image.Image:
        image_url = _image_to_data_url(image.convert("RGB"))
        last_error: Exception | None = None
        full_prompt = (
            "You are the Executor in an Agent Banana style image-to-image system. "
            "Do not answer in text. Generate exactly the requested output image. "
            + prompt
        )
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": full_prompt},
                                {"type": "image_url", "image_url": {"url": image_url}},
                            ],
                        }
                    ],
                    temperature=0.1,
                    max_tokens=768,
                    timeout=120,
                )
                image_b64 = _extract_first_image_b64(response.model_dump())
                if not image_b64:
                    raise RuntimeError("No image payload returned by NVIDIA image endpoint")
                return Image.open(__import__("io").BytesIO(base64.b64decode(image_b64))).convert("RGB")
            except Exception as exc:
                last_error = exc
                time.sleep(min(30, 2**attempt))
        raise RuntimeError(f"Dense vision generation failed: {last_error}") from last_error


def check_vision_banana_data(root: Path, output_dir: Path | None = None) -> dict[str, Any]:
    rows = []
    for dataset, task, rel_path, note in DATASET_STATUS_ROWS:
        path = root / rel_path
        available = _dataset_available(dataset, path)
        rows.append(
            {
                "dataset": dataset,
                "task": task,
                "path": str(path),
                "available": available,
                "note": note,
            }
        )
    report = {
        "data_root": str(root),
        "supported_dense_tasks": SUPPORTED_DENSE_TASKS,
        "rows": rows,
    }
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "vision_banana_data_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (output_dir / "vision_banana_data_status.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return report


def run_dense_vision_task(config: DenseRunConfig) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if config.task == "cityscapes":
        return _eval_cityscapes(config)
    if config.task == "reasonseg":
        return _eval_hf_binary_segmentation(config, repo_id="Ricky06662/ReasonSeg_val", split="test", metric_key="reasonseg_giou")
    if config.task == "refcocog":
        return _eval_hf_binary_segmentation(config, repo_id="Zilun/RefCOCOg_val", split="val", metric_key="refcocog_ciou")
    if config.task == "nyuv2-depth":
        return _eval_depth(config, _discover_nyuv2_samples(config.data_dir), dataset_name="nyuv2")
    if config.task == "nyuv2-normals":
        return _eval_normals(config, _discover_nyuv2_samples(config.data_dir), dataset_name="nyuv2")
    if config.task == "diode-indoor-depth":
        return _eval_depth(config, _discover_diode_samples(config.data_dir / "indoors"), dataset_name="diode-indoor", max_depth=80.0)
    if config.task == "diode-outdoor-depth":
        return _eval_depth(config, _discover_diode_samples(config.data_dir / "outdoor"), dataset_name="diode-outdoor", max_depth=150.0)
    raise ValueError(f"Unsupported dense task: {config.task}")


def compare_vision_banana_paper(results_json: Path, output_dir: Path) -> dict[str, Any]:
    data = json.loads(results_json.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for metric, local in _flatten_metrics(data).items():
        paper = PAPER_VISION_BANANA.get(metric)
        if paper is None:
            continue
        rows.append(
            {
                "metric": metric,
                "local_agent_banana": local,
                "vision_banana_paper": paper,
                "delta": local - paper if isinstance(local, (int, float)) else None,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "vision_banana_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "local_agent_banana", "vision_banana_paper", "delta"])
        writer.writeheader()
        writer.writerows(rows)
    md_path = output_dir / "VISION_BANANA_COMPARISON.md"
    lines = [
        "# Vision Banana Paper Comparison",
        "",
        "This compares local Agent Banana vanilla dense-vision results against the reported Vision Banana paper numbers.",
        "",
        "| Metric | Local Agent Banana | Vision Banana paper | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {_fmt(row['local_agent_banana'])} | {_fmt(row['vision_banana_paper'])} | {_fmt(row['delta'])} |"
        )
    if not rows:
        lines.append("| No overlapping metric in result file |  |  |  |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rows": rows, "csv": str(csv_path), "markdown": str(md_path)}


def _dataset_available(dataset: str, path: Path) -> bool:
    if dataset == "ImgEdit":
        return (path / "basic_edit.json").exists() or path.exists()
    if dataset == "Cityscapes":
        return (path / "leftImg8bit" / "val").is_dir() and (path / "gtFine" / "val").is_dir()
    if dataset == "NYUv2":
        return (path / "images").is_dir() and (path / "depth").is_dir()
    if dataset == "DIODE":
        return (path / "indoors").is_dir() or (path / "outdoor").is_dir()
    return path.exists() and any(path.iterdir()) if path.exists() else False


def _label_to_train(label_ids: np.ndarray) -> np.ndarray:
    out = np.full_like(label_ids, IGNORE, dtype=np.uint8)
    valid = label_ids < len(LABEL_ID_TO_TRAIN_ID)
    out[valid] = LABEL_ID_TO_TRAIN_ID[label_ids[valid]]
    return out.astype(np.int32)


def _cityscapes_pairs(data_dir: Path) -> list[tuple[Path, Path]]:
    img_root = data_dir / "leftImg8bit" / "val"
    gt_root = data_dir / "gtFine" / "val"
    if not img_root.is_dir() or not gt_root.is_dir():
        raise FileNotFoundError(
            f"Cityscapes val not found. Expected {img_root} and {gt_root}. "
            "Download leftImg8bit_trainvaltest.zip and gtFine_trainvaltest.zip after Cityscapes registration."
        )
    pairs = []
    for city in sorted(img_root.iterdir()):
        if not city.is_dir():
            continue
        for img_path in sorted(city.glob("*_leftImg8bit.png")):
            stem = img_path.stem.replace("_leftImg8bit", "")
            gt_path = gt_root / city.name / f"{stem}_gtFine_labelIds.png"
            if gt_path.exists():
                pairs.append((img_path, gt_path))
    return pairs


def _build_cityscapes_prompt(gt_mask: np.ndarray) -> tuple[str, list[int]]:
    present = sorted(set(gt_mask.ravel()) - {IGNORE})
    parts = [f"the {CITYSCAPES_CLASSES[t]} {CITYSCAPES_PALETTE[t][0]}" for t in present]
    return "Convert this photo into a color-coded map: " + ", ".join(parts) + ", and everything else black.", present


def _build_cityscapes_prompt_7cat(gt_mask: np.ndarray) -> tuple[str, list[int]]:
    present_train = sorted(set(gt_mask.ravel()) - {IGNORE})
    present_cats = sorted(set(int(TRAINID_TO_7CAT[t]) for t in present_train))
    parts = [f"all {CAT7_GROUP_NAMES[c]} solid {CAT7_PALETTE[c][0]}" for c in present_cats]
    prompt = (
        "Turn this image into a flat segmentation mask using only solid colors. Paint "
        + ", ".join(parts)
        + ", and everything else solid black. Each object must be filled completely as one "
        "single-color region from edge to edge - no internal details should be visible. "
        "No textures, no gradients."
    )
    return prompt, present_cats


def _decode_segmentation(vis: Image.Image, size: tuple[int, int], present: list[int]) -> np.ndarray:
    width, height = size
    rgb = np.array(vis.convert("RGB").resize((width, height), Image.Resampling.NEAREST), dtype=np.float32)
    colours = np.array([CITYSCAPES_PALETTE[t][1] for t in present] + [(0, 0, 0)], dtype=np.float32)
    dists = np.linalg.norm(rgb[:, :, None, :] - colours[None, None, :, :], axis=-1)
    best = np.argmin(dists, axis=-1)
    mask = np.full((height, width), IGNORE, dtype=np.int32)
    for idx, train_id in enumerate(present):
        mask[best == idx] = train_id
    return mask


def _decode_segmentation_7cat(vis: Image.Image, size: tuple[int, int], present_cats: list[int]) -> np.ndarray:
    width, height = size
    rgb = np.array(vis.convert("RGB").resize((width, height), Image.Resampling.NEAREST), dtype=np.float32)
    colours = np.array([CAT7_PALETTE[c][1] for c in present_cats] + [(0, 0, 0)], dtype=np.float32)
    dists = np.linalg.norm(rgb[:, :, None, :] - colours[None, None, :, :], axis=-1)
    best = np.argmin(dists, axis=-1)
    mask = np.full((height, width), IGNORE, dtype=np.int32)
    for idx, cat_id in enumerate(present_cats):
        mask[best == idx] = cat_id
    return mask


def _seg_counts(pred: np.ndarray, gt: np.ndarray, n_classes: int) -> dict[str, Any]:
    valid = gt != IGNORE
    pred_valid, gt_valid = pred[valid], gt[valid]
    return {
        "intersection": [int(((pred_valid == c) & (gt_valid == c)).sum()) for c in range(n_classes)],
        "union": [int(((pred_valid == c) | (gt_valid == c)).sum()) for c in range(n_classes)],
        "correct": int((pred_valid == gt_valid).sum()),
        "total": int(len(gt_valid)),
    }


def _aggregate_segmentation(counts: list[dict[str, Any]], names: list[str]) -> dict[str, Any]:
    if not counts:
        return {}
    n_classes = len(names)
    intersection = np.array([row["intersection"] for row in counts], dtype=np.float64).sum(axis=0)
    union = np.array([row["union"] for row in counts], dtype=np.float64).sum(axis=0)
    supported = union > 0
    per_class = {
        names[i]: float(intersection[i] / union[i])
        for i in range(n_classes)
        if supported[i]
    }
    return {
        "miou": float(np.mean(list(per_class.values()))) if per_class else 0.0,
        "pixel_accuracy": float(sum(row["correct"] for row in counts) / max(sum(row["total"] for row in counts), 1)),
        "per_class_iou": per_class,
    }


def _eval_cityscapes(config: DenseRunConfig) -> dict[str, Any]:
    pairs = _cityscapes_pairs(config.data_dir)
    if config.limit:
        pairs = pairs[: config.limit]
    pred_dir = config.output_dir / "predictions"
    pred7_dir = config.output_dir / "predictions_7cat"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred7_dir.mkdir(parents=True, exist_ok=True)
    prompt_examples = {}

    def run_one(index_pair: tuple[int, tuple[Path, Path]]) -> tuple[dict[str, Any], dict[str, Any]]:
        i, (img_path, gt_path) = index_pair
        image = Image.open(img_path).convert("RGB")
        gt = _label_to_train(np.array(Image.open(gt_path), dtype=np.int32))
        prompt, present = _build_cityscapes_prompt(gt)
        prompt7, present7 = _build_cityscapes_prompt_7cat(gt)
        vis_path = pred_dir / f"{i:06d}_vis.png"
        mask_path = pred_dir / f"{i:06d}.npy"
        vis7_path = pred7_dir / f"{i:06d}_vis.png"
        mask7_path = pred7_dir / f"{i:06d}.npy"
        agent = NvidiaDenseVisionAgent(config.model)
        if mask_path.exists() and not config.overwrite:
            pred = np.load(mask_path)
        else:
            vis = Image.open(vis_path).convert("RGB") if vis_path.exists() and not config.overwrite else agent.generate(image, prompt)
            vis.save(vis_path)
            pred = _decode_segmentation(vis, image.size, present)
            np.save(mask_path, pred)
        gt_safe = np.where((gt >= 0) & (gt < len(TRAINID_TO_7CAT)), gt, 0)
        gt7 = np.where((gt >= 0) & (gt < len(TRAINID_TO_7CAT)), TRAINID_TO_7CAT[gt_safe], IGNORE)
        if mask7_path.exists() and not config.overwrite:
            pred7 = np.load(mask7_path)
        else:
            vis7 = Image.open(vis7_path).convert("RGB") if vis7_path.exists() and not config.overwrite else agent.generate(image, prompt7)
            vis7.save(vis7_path)
            pred7 = _decode_segmentation_7cat(vis7, image.size, present7)
            np.save(mask7_path, pred7)
        return _seg_counts(pred, gt, len(CITYSCAPES_CLASSES)), _seg_counts(pred7, gt7, len(CAT7_NAMES))

    prompt_examples["19"] = _build_cityscapes_prompt(_label_to_train(np.array(Image.open(pairs[0][1]), dtype=np.int32)))[0] if pairs else ""
    prompt_examples["7cat"] = _build_cityscapes_prompt_7cat(_label_to_train(np.array(Image.open(pairs[0][1]), dtype=np.int32)))[0] if pairs else ""
    (config.output_dir / "prompt_examples.json").write_text(json.dumps(prompt_examples, indent=2), encoding="utf-8")

    counts19: list[dict[str, Any]] = []
    counts7: list[dict[str, Any]] = []
    for count19, count7 in _run_parallel(run_one, list(enumerate(pairs)), config.workers, "Cityscapes"):
        counts19.append(count19)
        counts7.append(count7)
    result = {
        "task": config.task,
        "model": config.model,
        "n_samples": len(pairs),
        "cityscapes_miou": _aggregate_segmentation(counts19, CITYSCAPES_CLASSES).get("miou"),
        "cityscapes_pixel_accuracy": _aggregate_segmentation(counts19, CITYSCAPES_CLASSES).get("pixel_accuracy"),
        "cityscapes_7cat_miou": _aggregate_segmentation(counts7, CAT7_NAMES).get("miou"),
        "cityscapes_7cat_pixel_accuracy": _aggregate_segmentation(counts7, CAT7_NAMES).get("pixel_accuracy"),
        "_segmentation_counts": counts19,
        "_segmentation_7cat_counts": counts7,
    }
    _write_result(config.output_dir, result)
    return result


def _eval_hf_binary_segmentation(
    config: DenseRunConfig,
    repo_id: str,
    split: str,
    metric_key: str,
) -> dict[str, Any]:
    from datasets import load_dataset, load_from_disk

    if config.data_dir.exists() and (config.data_dir / "dataset_info.json").exists():
        dataset = load_from_disk(str(config.data_dir))
    else:
        dataset = load_dataset(repo_id, split=split)
        config.data_dir.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(config.data_dir))
    if config.limit:
        dataset = dataset.select(range(min(config.limit, len(dataset))))

    vis_dir = config.output_dir / "mask_vis"
    pred_dir = config.output_dir / "mask_pred"
    vis_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    def run_one(index: int) -> dict[str, Any]:
        sample = dataset[index]
        image = sample["image"].convert("RGB")
        text = sample.get("text") or sample.get("question") or sample.get("answer") or ""
        gt = np.asarray(sample["mask"], dtype=bool)
        if gt.ndim != 2:
            gt = np.squeeze(gt).astype(bool)
        prompt = (
            "Generate a binary segmentation mask visualization for the input image. "
            f"The region corresponding to this expression is solid white: {text}. "
            "Every other pixel is solid black. No textures, no gradients, no outlines. "
            "Return only the black-and-white mask image."
        )
        vis_path = vis_dir / f"{index:06d}_vis.png"
        pred_path = pred_dir / f"{index:06d}.npy"
        error_path = pred_dir / f"{index:06d}.error.txt"
        error = None
        if pred_path.exists() and not config.overwrite:
            pred = np.load(pred_path).astype(bool)
        else:
            try:
                agent = NvidiaDenseVisionAgent(config.model)
                vis = Image.open(vis_path).convert("RGB") if vis_path.exists() and not config.overwrite else agent.generate(image, prompt)
                vis.save(vis_path)
                pred = _decode_binary_mask(vis, (gt.shape[1], gt.shape[0]))
            except Exception as exc:
                error = repr(exc)
                pred = np.zeros_like(gt, dtype=bool)
                error_path.write_text(error, encoding="utf-8")
            np.save(pred_path, pred)
        inter = int(np.logical_and(pred, gt).sum())
        union = int(np.logical_or(pred, gt).sum())
        return {
            "intersection": inter,
            "union": union,
            "iou": float(inter / union) if union else 0.0,
            "text": str(text),
            "error": error,
        }

    indices = list(range(len(dataset)))
    rows = [row for row in _run_parallel(run_one, indices, config.workers, config.task)]
    total_inter = sum(row["intersection"] for row in rows)
    total_union = sum(row["union"] for row in rows)
    result = {
        "task": config.task,
        "repo_id": repo_id,
        "split": split,
        "model": config.model,
        "n_samples": len(rows),
        metric_key: float(total_inter / total_union) if total_union else 0.0,
        "mean_iou": float(np.mean([row["iou"] for row in rows])) if rows else 0.0,
        "n_errors": sum(1 for row in rows if row.get("error")),
        "_per_sample_binary_segmentation": rows,
    }
    _write_result(config.output_dir, result)
    return result


def _decode_binary_mask(vis: Image.Image, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    rgb = np.asarray(vis.convert("RGB").resize((width, height), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    luma = np.dot(rgb, np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
    return luma >= 0.5


def _discover_nyuv2_samples(data_dir: Path) -> list[dict[str, Any]]:
    img_dir = data_dir / "images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"NYUv2 directory not found: expected {img_dir}")
    samples = []
    for img_path in sorted(img_dir.glob("*.png")):
        stem = img_path.stem
        samples.append(
            {
                "image": img_path,
                "depth": data_dir / "depth" / f"{stem}.npy",
                "depth_mask": None,
                "normals": data_dir / "normals" / f"{stem}.npy",
                "normals_mask": data_dir / "normals_mask" / f"{stem}.npy",
            }
        )
    return samples


def _discover_diode_samples(data_dir: Path) -> list[dict[str, Any]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"DIODE split directory not found: {data_dir}")
    samples = []
    for scene_dir in sorted(data_dir.iterdir()):
        if not scene_dir.is_dir() or not scene_dir.name.startswith("scene_"):
            continue
        for scan_dir in sorted(scene_dir.iterdir()):
            if not scan_dir.is_dir() or not scan_dir.name.startswith("scan_"):
                continue
            for img_path in sorted(scan_dir.glob("*.png")):
                stem = img_path.stem
                depth_path = scan_dir / f"{stem}_depth.npy"
                if depth_path.exists():
                    samples.append(
                        {
                            "image": img_path,
                            "depth": depth_path,
                            "depth_mask": scan_dir / f"{stem}_depth_mask.npy",
                            "normals": None,
                            "normals_mask": None,
                        }
                    )
    return samples


def _load_sample(sample: dict[str, Any]) -> tuple[Image.Image, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    image = Image.open(sample["image"]).convert("RGB")
    depth = np.load(sample["depth"]) if sample.get("depth") and Path(sample["depth"]).exists() else None
    depth_mask = np.load(sample["depth_mask"]) if sample.get("depth_mask") and Path(sample["depth_mask"]).exists() else None
    normals = np.load(sample["normals"]) if sample.get("normals") and Path(sample["normals"]).exists() else None
    normals_mask = np.load(sample["normals_mask"]) if sample.get("normals_mask") and Path(sample["normals_mask"]).exists() else None
    if depth is not None and depth.ndim == 3:
        depth = depth.squeeze()
    if depth_mask is not None and depth_mask.ndim == 3:
        depth_mask = depth_mask.squeeze()
    if normals is not None and normals.ndim == 3 and normals.shape[0] == 3:
        normals = np.transpose(normals, (1, 2, 0))
    return image, depth, depth_mask, normals, normals_mask


def _decode_depth_luma(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    resized = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float64) / 255.0
    return np.dot(rgb, np.array([0.2126, 0.7152, 0.0722], dtype=np.float64))


def _depth_metrics(pred: np.ndarray, gt: np.ndarray, min_depth: float, max_depth: float) -> dict[str, float]:
    valid = (gt > min_depth) & (gt < max_depth) & np.isfinite(pred)
    if valid.sum() < 10:
        return {}
    p = pred[valid].astype(np.float64)
    g = gt[valid].astype(np.float64)
    a, b = np.linalg.lstsq(np.stack([p, np.ones_like(p)], axis=-1), g, rcond=None)[0]
    aligned = np.clip(pred * a + b, min_depth, max_depth)
    p2 = aligned[valid]
    thresh = np.maximum(p2 / g, g / p2)
    return {
        "delta1": float((thresh < 1.25).mean()),
        "delta2": float((thresh < 1.25**2).mean()),
        "delta3": float((thresh < 1.25**3).mean()),
        "abs_rel": float(np.mean(np.abs(p2 - g) / g)),
        "rmse": float(np.sqrt(np.mean((p2 - g) ** 2))),
        "affine_a": float(a),
        "affine_b": float(b),
    }


def _eval_depth(config: DenseRunConfig, samples: list[dict[str, Any]], dataset_name: str, min_depth: float = 1e-3, max_depth: float = 10.0) -> dict[str, Any]:
    if config.limit:
        samples = samples[: config.limit]
    vis_dir = config.output_dir / "depth_vis"
    pred_dir = config.output_dir / "depth_pred"
    vis_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "prompt_depth.txt").write_text(DEPTH_PROMPT, encoding="utf-8")

    def run_one(index_sample: tuple[int, dict[str, Any]]) -> dict[str, float]:
        i, sample = index_sample
        image, gt_depth, gt_mask, _, _ = _load_sample(sample)
        if gt_depth is None:
            return {}
        pred_path = pred_dir / f"{i:06d}.npy"
        vis_path = vis_dir / f"{i:06d}_vis.png"
        if pred_path.exists() and not config.overwrite:
            pred = np.load(pred_path)
        else:
            agent = NvidiaDenseVisionAgent(config.model)
            vis = Image.open(vis_path).convert("RGB") if vis_path.exists() and not config.overwrite else agent.generate(image, DEPTH_PROMPT)
            vis.save(vis_path)
            pred = _decode_depth_luma(vis, image.size)
            np.save(pred_path, pred)
        gt = gt_depth.copy()
        if gt_mask is not None:
            gt[gt_mask == 0] = 0
        if pred.shape != gt.shape:
            pred_img = Image.fromarray((pred * 255).clip(0, 255).astype(np.uint8))
            pred = np.asarray(pred_img.resize((gt.shape[1], gt.shape[0]), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
        return _depth_metrics(pred, gt, min_depth, max_depth)

    per_sample = [m for m in _run_parallel(run_one, list(enumerate(samples)), config.workers, f"{dataset_name} depth") if m]
    avg = _mean_dict(per_sample)
    result = {
        "task": config.task,
        "dataset": dataset_name,
        "model": config.model,
        "n_samples": len(samples),
        f"depth_{dataset_name.replace('-', '_')}_delta1": avg.get("delta1"),
        f"depth_{dataset_name.replace('-', '_')}_abs_rel": avg.get("abs_rel"),
        "depth_affine": avg,
        "_per_sample_depth": per_sample,
    }
    if dataset_name == "nyuv2":
        result["depth_nyu_delta1"] = avg.get("delta1")
    if dataset_name == "diode-indoor":
        result["depth_diode_indoor_delta1"] = avg.get("delta1")
    _write_result(config.output_dir, result)
    return result


def _decode_normals(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    resized = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float64) / 255.0
    normals = rgb * 2.0 - 1.0
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.clip(norm, 1e-8, None)


def _normal_metrics(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray | None, axis_perm: tuple[int, ...], axis_signs: tuple[int, int, int]) -> dict[str, float]:
    if gt.ndim == 3 and gt.shape[0] == 3:
        gt = np.transpose(gt, (1, 2, 0))
    gt_norm = np.linalg.norm(gt, axis=-1, keepdims=True)
    gt_unit = gt / np.clip(gt_norm, 1e-8, None)
    pred_unit = pred[:, :, list(axis_perm)] * np.array(axis_signs, dtype=np.float64)
    pred_unit = pred_unit / np.clip(np.linalg.norm(pred_unit, axis=-1, keepdims=True), 1e-8, None)
    valid = np.squeeze(gt_norm, axis=-1) > 0.1
    if valid_mask is not None:
        valid &= valid_mask.astype(bool)
    if pred_unit.shape[:2] != gt_unit.shape[:2]:
        pred_img = Image.fromarray(((pred_unit + 1) * 127.5).clip(0, 255).astype(np.uint8))
        pred_unit = _decode_normals(pred_img, (gt_unit.shape[1], gt_unit.shape[0]))
    angles = np.degrees(np.arccos(np.clip(np.sum(pred_unit * gt_unit, axis=-1), -1.0, 1.0)))[valid]
    if angles.size < 10:
        return {}
    return {
        "mean": float(np.mean(angles)),
        "median": float(np.median(angles)),
        "rmse": float(np.sqrt(np.mean(angles**2))),
        "acc_11.25": float((angles < 11.25).mean()),
        "acc_22.5": float((angles < 22.5).mean()),
        "acc_30": float((angles < 30.0).mean()),
    }


def _eval_normals(config: DenseRunConfig, samples: list[dict[str, Any]], dataset_name: str) -> dict[str, Any]:
    if config.limit:
        samples = samples[: config.limit]
    vis_dir = config.output_dir / "normals_vis"
    pred_dir = config.output_dir / "normals_pred"
    vis_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "prompt_normals.txt").write_text(NORMALS_PROMPT, encoding="utf-8")

    def generate_pred(i: int, sample: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        image, _, _, gt_normals, gt_mask = _load_sample(sample)
        if gt_normals is None:
            raise RuntimeError(f"Missing normals for sample {i}")
        pred_path = pred_dir / f"{i:06d}.npy"
        vis_path = vis_dir / f"{i:06d}_vis.png"
        if pred_path.exists() and not config.overwrite:
            pred = np.load(pred_path)
        else:
            agent = NvidiaDenseVisionAgent(config.model)
            vis = Image.open(vis_path).convert("RGB") if vis_path.exists() and not config.overwrite else agent.generate(image, NORMALS_PROMPT)
            vis.save(vis_path)
            pred = _decode_normals(vis, image.size)
            np.save(pred_path, pred)
        return pred, gt_normals, gt_mask

    valid_indices = [i for i, sample in enumerate(samples) if sample.get("normals") and Path(sample["normals"]).exists()]
    calib_indices = valid_indices[: min(5, len(valid_indices))]
    import itertools

    combo_errors: dict[tuple[tuple[int, ...], tuple[int, int, int]], list[float]] = {}
    for i in calib_indices:
        pred, gt_normals, gt_mask = generate_pred(i, samples[i])
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product([1, -1], repeat=3):
                metrics = _normal_metrics(pred, gt_normals, gt_mask, perm, signs)
                if metrics:
                    combo_errors.setdefault((perm, signs), []).append(metrics["mean"])
    if combo_errors:
        best = min(combo_errors, key=lambda key: float(np.mean(combo_errors[key])))
        axis_perm, axis_signs = best
    else:
        axis_perm, axis_signs = (0, 1, 2), (1, 1, 1)
    (config.output_dir / "normal_convention.json").write_text(
        json.dumps({"perm": list(axis_perm), "signs": list(axis_signs)}, indent=2),
        encoding="utf-8",
    )

    def run_one(index_sample: tuple[int, dict[str, Any]]) -> dict[str, float]:
        i, sample = index_sample
        if not sample.get("normals") or not Path(sample["normals"]).exists():
            return {}
        pred, gt_normals, gt_mask = generate_pred(i, sample)
        return _normal_metrics(pred, gt_normals, gt_mask, axis_perm, axis_signs)

    per_sample = [m for m in _run_parallel(run_one, [(i, samples[i]) for i in valid_indices], config.workers, f"{dataset_name} normals") if m]
    avg = _mean_dict(per_sample)
    result = {
        "task": config.task,
        "dataset": dataset_name,
        "model": config.model,
        "n_samples": len(per_sample),
        f"normal_{dataset_name}_mean": avg.get("mean"),
        f"normal_{dataset_name}_median": avg.get("median"),
        "normal_metrics": avg,
        "_per_sample_normals": per_sample,
    }
    if dataset_name == "nyuv2":
        result["normal_nyuv2_mean"] = avg.get("mean")
    _write_result(config.output_dir, result)
    return result


def _run_parallel(fn, items: list[Any], workers: int, desc: str):
    if workers <= 1:
        for item in tqdm(items, desc=desc):
            yield fn(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, item): item for item in items}
        for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
            yield future.result()


def _mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {key: float(np.mean([row[key] for row in rows if key in row])) for key in keys}


def _write_result(output_dir: Path, result: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def _flatten_metrics(data: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in data.items():
        if isinstance(value, (int, float)) and not key.startswith("_"):
            out[key] = float(value)
        elif isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, (int, float)):
                    out[f"{key}_{sub_key}"] = float(sub_value)
    return out


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
