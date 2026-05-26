from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.metrics import structural_similarity

from .schemas import SceneState, ToolCall


def otsu_background_metrics(before: Image.Image, after: Image.Image) -> dict[str, float | None]:
    a = np.asarray(before.convert("RGB"), dtype=np.float32)
    b = np.asarray(after.convert("RGB").resize(before.size), dtype=np.float32)
    diff = np.mean(np.abs(a - b), axis=2)
    if float(diff.max()) == 0.0:
        mask = np.ones(diff.shape, dtype=bool)
    else:
        try:
            th = threshold_otsu(diff.astype(np.uint8))
        except ValueError:
            th = float(diff.mean())
        mask = diff <= th
        if mask.mean() < 0.05:
            mask = diff <= np.percentile(diff, 75)
    mse = np.mean((a[mask] - b[mask]) ** 2) if mask.any() else float("nan")
    psnr = 99.0 if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(max(mse, 1e-9)))
    try:
        _, ssim_map = structural_similarity(a, b, channel_axis=2, data_range=255, full=True)
        if ssim_map.ndim == 3:
            ssim_map = ssim_map.mean(axis=2)
        ssim = float(np.mean(ssim_map[mask])) if mask.any() else None
    except Exception:
        ssim = None
    return {
        "psnr_om": float(psnr),
        "ssim_om": ssim,
        "lpips_om": None,
        "background_mask_fraction": float(mask.mean()),
    }


def state_scores(previous: SceneState, predicted: SceneState, target: SceneState, commands: list[ToolCall]) -> dict[str, Any]:
    targeted = {cmd.target_id for cmd in commands if cmd.target_id}
    for cmd in commands:
        if cmd.object and cmd.object.get("id"):
            targeted.add(cmd.object["id"])
    if_scores = []
    for cmd in commands:
        if cmd.action == "remove" and cmd.target_id:
            if_scores.append(1.0 if predicted.get(cmd.target_id) is None else 0.0)
    for target_obj in target.objects:
        if targeted and target_obj.id not in targeted and target_obj.name not in targeted:
            continue
        pred_obj = predicted.get(target_obj.id) or predicted.get(target_obj.name)
        if_scores.extend(_object_attr_scores(pred_obj, target_obj))
    if not if_scores:
        if_scores = [1.0 if _states_equal(predicted, target) else 0.0]

    preserved_scores = []
    for prev_obj in previous.objects:
        if prev_obj.id in targeted or prev_obj.name in targeted:
            continue
        pred_obj = predicted.get(prev_obj.id) or predicted.get(prev_obj.name)
        preserved_scores.extend(_object_attr_scores(pred_obj, prev_obj))
    return {
        "if": float(np.mean(if_scores)) if if_scores else 1.0,
        "ic": float(np.mean(preserved_scores)) if preserved_scores else 1.0,
        "if_count": len(if_scores),
        "ic_count": len(preserved_scores),
    }


def _object_attr_scores(pred_obj, target_obj) -> list[float]:
    if pred_obj is None:
        return [0.0]
    attrs = ["name", "color", "size", "material", "shape"]
    scores = []
    for attr in attrs:
        expected = target_obj.attr(attr)
        if expected is None:
            continue
        got = pred_obj.attr(attr)
        scores.append(1.0 if _norm(got) == _norm(expected) else 0.0)
    if target_obj.bbox:
        scores.append(_bbox_score(pred_obj.bbox, target_obj.bbox))
    return scores or [1.0]


def _bbox_score(a: list[int], b: list[int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    inter_w = max(0, min(ax1, bx1) - max(ax0, bx0))
    inter_h = max(0, min(ay1, by1) - max(ay0, by0))
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union else 0.0


def _states_equal(a: SceneState, b: SceneState) -> bool:
    return a.to_dict() == b.to_dict()


def _norm(value: Any) -> str:
    return str(value).strip().lower()
