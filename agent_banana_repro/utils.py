from __future__ import annotations

import base64
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image


COLOR_RGB = {
    "black": (20, 20, 20),
    "white": (240, 240, 235),
    "red": (212, 50, 45),
    "green": (46, 145, 83),
    "sea-foam green": (123, 190, 164),
    "blue": (55, 105, 215),
    "yellow": (232, 204, 65),
    "orange": (230, 130, 45),
    "brown": (126, 82, 48),
    "purple": (140, 85, 172),
    "pink": (227, 132, 165),
    "gray": (130, 130, 130),
    "grey": (130, 130, 130),
    "cream": (232, 218, 180),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def robust_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def image_to_data_url(path: Path, max_side: int = 1536) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def clamp_bbox(bbox: list[int], width: int, height: int, pad: int = 0) -> tuple[int, int, int, int]:
    x, y, w, h = [int(v) for v in bbox]
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(width, x + w + pad)
    y1 = min(height, y + h + pad)
    return x0, y0, x1, y1


def rgb_for_color(name: str | None) -> tuple[int, int, int]:
    if not name:
        return (128, 128, 128)
    key = str(name).lower().strip()
    return COLOR_RGB.get(key, (128, 128, 128))

