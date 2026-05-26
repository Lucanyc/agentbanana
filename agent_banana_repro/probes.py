from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def probe_gemini_image(output_dir: Path, model: str = "gemini-3-pro-image-preview") -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / "input.png"
    _write_probe_image(input_path)
    status: dict[str, Any] = {
        "backend": "gemini",
        "model": model,
        "input_path": str(input_path),
        "ok": False,
        "output_path": None,
        "error": None,
    }
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        image = Image.open(input_path)
        response = client.models.generate_content(
            model=model,
            contents=["Change the blue box to sea-foam green. Return only the edited image.", image],
            config=types.GenerateContentConfig(response_modalities=["Image"]),
        )
        for part in response.parts:
            if getattr(part, "inline_data", None) is not None:
                output_path = output_dir / "output.png"
                part.as_image().save(output_path)
                status.update(ok=True, output_path=str(output_path))
                break
        if not status["ok"]:
            status["error"] = "Gemini returned no image part."
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    (output_dir / "probe_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def _write_probe_image(path: Path) -> None:
    image = Image.new("RGB", (512, 512), (240, 240, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((160, 190, 360, 320), fill=(35, 90, 220), outline=(20, 40, 90), width=6)
    draw.text((150, 340), "blue box", fill=(0, 0, 0))
    image.save(path)
