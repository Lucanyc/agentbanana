from __future__ import annotations

import base64
import os
import re
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .schemas import ObjectState, SceneState, ToolCall
from .utils import clamp_bbox, rgb_for_color


class EditorBackend:
    name = "base"

    def apply(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        raise NotImplementedError


class LocalLayerEditor(EditorBackend):
    """Small deterministic ILD backend for tests and no-API smoke runs."""

    name = "local-layer"

    def apply(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        image = image.convert("RGB")
        next_state = state.copy()
        if call.action == "undo":
            return image, next_state, {"noop": True, "note": "Runner handles undo by restoring the previous graph node."}
        if call.action == "adjust":
            return self._adjust(image, next_state, call)
        if call.action == "remove":
            return self._remove(image, next_state, call)
        if call.action == "add":
            return self._add(image, next_state, call)
        if call.action == "replace":
            image, next_state, _ = self._remove(image, next_state, call)
            replacement = call.object or {"id": f"{call.target_id}_replacement", "name": "replacement", "bbox": call.bbox}
            return self._add(image, next_state, ToolCall(action="add", object=replacement, prompt=call.prompt))
        raise ValueError(f"Unsupported action: {call.action}")

    def _object_mask(self, size: tuple[int, int], obj: ObjectState | None, bbox: list[int] | None) -> tuple[Image.Image, tuple[int, int, int, int]]:
        width, height = size
        box = bbox or (obj.bbox if obj else [0, 0, width, height])
        x0, y0, x1, y1 = clamp_bbox(box, width, height, pad=12)
        mask = Image.new("L", size, 0)
        draw = ImageDraw.Draw(mask)
        shape = (obj.shape if obj else None) or "rectangle"
        if shape in {"circle", "ellipse", "sphere"}:
            draw.ellipse((x0, y0, x1, y1), fill=255)
        else:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=max(8, min(x1 - x0, y1 - y0) // 12), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=5))
        return mask, (x0, y0, x1, y1)

    def _adjust(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        obj = state.get(call.target_id or "") if call.target_id else None
        mask, bbox = self._object_mask(image.size, obj, call.bbox)
        color = rgb_for_color(str(call.value or "gray"))
        gray = image.convert("L")
        color_layer = Image.new("RGB", image.size, color)
        shaded = Image.composite(color_layer, image, mask)
        alpha = np.asarray(mask, dtype=np.float32) / 255.0
        src = np.asarray(image, dtype=np.float32)
        dst = np.asarray(shaded, dtype=np.float32)
        lum = np.asarray(gray, dtype=np.float32)[..., None] / 255.0
        dst = dst * (0.55 + 0.45 * lum)
        out = src * (1.0 - alpha[..., None]) + dst * alpha[..., None]
        if obj and call.attribute:
            obj.set_attr(call.attribute, call.value)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), state, {"bbox": bbox, "mask_coverage": float(alpha.mean())}

    def _remove(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        obj = state.get(call.target_id or "") if call.target_id else None
        mask, bbox = self._object_mask(image.size, obj, call.bbox)
        blurred = image.filter(ImageFilter.GaussianBlur(radius=22))
        out = Image.composite(blurred, image, mask)
        if obj:
            state.remove(obj.id)
        return out, state, {"bbox": bbox, "mask_coverage": float(np.asarray(mask).mean() / 255.0)}

    def _add(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        obj_data = dict(call.object or {})
        bbox = obj_data.get("bbox") or call.bbox or _default_add_bbox(image.size, len(state.objects))
        inferred_name = obj_data.get("name") or _infer_added_name(call)
        obj = ObjectState.from_dict(
            {
                "id": obj_data.get("id") or call.target_id or _slug(inferred_name) or f"obj_{len(state.objects) + 1}",
                "name": inferred_name,
                "bbox": bbox,
                "color": obj_data.get("color") or call.value or "yellow",
                "shape": obj_data.get("shape") or _infer_shape(inferred_name),
                "size": obj_data.get("size"),
                "material": obj_data.get("material"),
            }
        )
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        x0, y0, x1, y1 = clamp_bbox(obj.bbox, *image.size)
        fill = rgb_for_color(obj.color) + (230,)
        outline = (40, 40, 40, 180)
        if obj.shape in {"circle", "ellipse", "sphere"}:
            draw.ellipse((x0, y0, x1, y1), fill=fill, outline=outline, width=4)
        else:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=max(8, min(x1 - x0, y1 - y0) // 10), fill=fill, outline=outline, width=4)
        out = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        state.upsert(obj)
        return out, state, {"bbox": [x0, y0, x1 - x0, y1 - y0], "mask_coverage": ((x1 - x0) * (y1 - y0)) / (image.size[0] * image.size[1])}


class GeminiLayerEditor(EditorBackend):
    """Nano-Banana/Gemini style localized editor.

    The model name is intentionally configurable because public API ids move.
    The default follows the paper's Nano Banana Pro wording.
    """

    name = "gemini-layer"

    def __init__(self, model: str = "gemini-3-pro-image-preview"):
        from google import genai

        self.model = model
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.fallback = LocalLayerEditor()

    def apply(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        if call.action == "undo":
            return image, state.copy(), {"noop": True}
        obj = state.get(call.target_id or "") if call.target_id else None
        bbox = call.bbox or (obj.bbox if obj else None)
        if bbox is None and call.action != "add":
            return self.fallback.apply(image, state, call)
        patch, box = _extract_patch(image, bbox or _default_add_bbox(image.size, len(state.objects)))
        prompt = call.prompt or f"Apply this local edit: {call.to_dict()}. Preserve boundaries and lighting."
        try:
            edited_patch = self._generate_patch(patch, prompt)
        except Exception as exc:
            out, next_state, diag = self.fallback.apply(image, state, call)
            diag["gemini_error"] = repr(exc)
            diag["fallback"] = True
            return out, next_state, diag
        out = _fuse_patch(image, edited_patch, box)
        next_state = _apply_symbolic_state(state, call, image.size)
        return out, next_state, {"bbox": box, "model": self.model}

    def _generate_patch(self, patch: Image.Image, prompt: str) -> Image.Image:
        from google.genai import types

        buf = BytesIO()
        patch.convert("RGB").save(buf, format="PNG")
        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                "Edit this image patch only. " + prompt,
            ],
            config=types.GenerateContentConfig(responseModalities=["TEXT", "IMAGE"]),
        )
        for part in response.candidates[0].content.parts:
            inline = getattr(part, "inline_data", None) or getattr(part, "inlineData", None)
            if inline and inline.data:
                data = inline.data
                if isinstance(data, str):
                    data = base64.b64decode(data)
                return Image.open(BytesIO(data)).convert("RGB").resize(patch.size, Image.Resampling.LANCZOS)
        raise RuntimeError("Gemini response did not include an image part")


class OpenAIImageLayerEditor(EditorBackend):
    name = "openai-image-layer"

    def __init__(self, model: str = "gpt-image-1"):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.fallback = LocalLayerEditor()

    def apply(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        if call.action == "undo":
            return image, state.copy(), {"noop": True}
        obj = state.get(call.target_id or "") if call.target_id else None
        bbox = call.bbox or (obj.bbox if obj else _default_add_bbox(image.size, len(state.objects)))
        patch, box = _extract_patch(image, bbox)
        prompt = call.prompt or f"Apply this local edit: {call.to_dict()}. Preserve boundaries and lighting."
        try:
            edited_patch = self._edit_patch(patch, prompt)
        except Exception as exc:
            out, next_state, diag = self.fallback.apply(image, state, call)
            diag["openai_image_error"] = repr(exc)
            diag["fallback"] = True
            return out, next_state, diag
        out = _fuse_patch(image, edited_patch, box)
        return out, _apply_symbolic_state(state, call, image.size), {"bbox": box, "model": self.model}

    def _edit_patch(self, patch: Image.Image, prompt: str) -> Image.Image:
        with tempfile.NamedTemporaryFile(suffix=".png") as handle:
            patch.convert("RGB").save(handle.name)
            with open(handle.name, "rb") as image_file:
                response = self.client.images.edit(
                    model=self.model,
                    image=image_file,
                    prompt=prompt,
                    size="auto",
                    quality="high",
                    response_format="b64_json",
                )
        data = base64.b64decode(response.data[0].b64_json)
        return Image.open(BytesIO(data)).convert("RGB").resize(patch.size, Image.Resampling.LANCZOS)


class NvidiaGeminiImageLayerEditor(EditorBackend):
    """NVIDIA-hosted Gemini image preview backend.

    This follows NVIDIA's OpenAI-compatible chat API, where image payloads are
    returned in message.images or as data URLs/base64 text.
    """

    name = "nvidia-gemini-image"

    def __init__(self, model: str = "gcp/google/gemini-3-pro-image-preview"):
        from openai import OpenAI

        self.model = model
        api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("NVIDIA_IMAGE_BASE_URL") or os.environ.get("NVIDIA_BASE_URL") or "https://inference-api.nvidia.com"
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.fallback = LocalLayerEditor()

    def apply(self, image: Image.Image, state: SceneState, call: ToolCall) -> tuple[Image.Image, SceneState, dict]:
        if call.action == "undo":
            return image, state.copy(), {"noop": True}
        obj = state.get(call.target_id or "") if call.target_id else None
        bbox = call.bbox or (obj.bbox if obj else _default_add_bbox(image.size, len(state.objects)))
        patch, box = _extract_patch(image, bbox)
        prompt = call.prompt or f"Apply this local edit: {call.to_dict()}. Preserve boundaries and lighting."
        try:
            edited_patch = self._edit_patch(patch, prompt)
        except Exception as exc:
            out, next_state, diag = self.fallback.apply(image, state, call)
            diag["nvidia_gemini_error"] = repr(exc)
            diag["fallback"] = True
            return out, next_state, diag
        out = _fuse_patch(image, edited_patch, box)
        return out, _apply_symbolic_state(state, call, image.size), {"bbox": box, "model": self.model}

    def _edit_patch(self, patch: Image.Image, prompt: str) -> Image.Image:
        data_url = _image_to_data_url(patch)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Edit this image patch only. Return the edited image. "
                                "Preserve composition, lighting, perspective, and unchanged pixels. "
                                + prompt
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.3,
            max_tokens=512,
        )
        image_b64 = _extract_first_image_b64(response.model_dump())
        if image_b64 is None:
            raise RuntimeError("NVIDIA Gemini response did not include an image payload")
        return Image.open(BytesIO(base64.b64decode(image_b64))).convert("RGB").resize(patch.size, Image.Resampling.LANCZOS)


def build_editor(provider: str, model: str | None = None) -> EditorBackend:
    provider = provider.lower()
    if provider in {"local", "mock", "deterministic"}:
        return LocalLayerEditor()
    if provider in {"gemini", "nanobanana", "nano-banana"}:
        return GeminiLayerEditor(model=model or "gemini-3-pro-image-preview")
    if provider in {"openai", "gpt-image"}:
        return OpenAIImageLayerEditor(model=model or "gpt-image-1")
    if provider in {"nvidia", "nvidia-gemini", "nvidia-gemini-image", "nanobanana-nvidia"}:
        return NvidiaGeminiImageLayerEditor(model=model or os.environ.get("NVIDIA_IMAGE_MODEL") or "gcp/google/gemini-3-pro-image-preview")
    raise ValueError(f"Unknown editor provider: {provider}")


def _extract_patch(image: Image.Image, bbox: list[int], pad: int = 32) -> tuple[Image.Image, tuple[int, int, int, int]]:
    box = clamp_bbox(bbox, *image.size, pad=pad)
    return image.crop(box), box


def _fuse_patch(image: Image.Image, patch: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = box
    patch = patch.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    out = image.copy().convert("RGB")
    mask = Image.new("L", patch.size, 255).filter(ImageFilter.GaussianBlur(radius=3))
    out.paste(patch, (x0, y0), mask)
    return out


def _default_add_bbox(size: tuple[int, int], index: int) -> list[int]:
    width, height = size
    w, h = max(80, width // 10), max(80, height // 10)
    x = min(width - w - 20, 80 + index * (w + 25))
    y = min(height - h - 20, height // 2 + index * 10)
    return [x, y, w, h]


def _apply_symbolic_state(state: SceneState, call: ToolCall, image_size: tuple[int, int]) -> SceneState:
    local = LocalLayerEditor()
    blank = Image.new("RGB", image_size, (0, 0, 0))
    _, next_state, _ = local.apply(blank, state, call)
    return next_state


def _image_to_data_url(image: Image.Image) -> str:
    buf = BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _extract_first_image_b64(payload: dict) -> str | None:
    for choice in payload.get("choices", []):
        message = choice.get("message") or {}
        for image in message.get("images") or []:
            image_url = (image.get("image_url") or {}).get("url")
            if isinstance(image_url, str):
                found = _extract_image_from_text(image_url)
                if found:
                    return found
        content = message.get("content")
        if isinstance(content, str):
            found = _extract_image_from_text(content)
            if found:
                return found
        elif isinstance(content, list):
            for part in content:
                text = part.get("text") if isinstance(part, dict) else None
                if isinstance(text, str):
                    found = _extract_image_from_text(text)
                    if found:
                        return found
    return None


def _extract_image_from_text(text: str) -> str | None:
    data_url_match = re.search(r"data:image/[-a-zA-Z0-9.+]+;base64,([A-Za-z0-9+/=\s]+)", text)
    if data_url_match:
        return re.sub(r"\s+", "", data_url_match.group(1))
    stripped = text.strip()
    if len(stripped) >= 100 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", stripped):
        return re.sub(r"\s+", "", stripped)
    code_match = re.search(r"```(?:base64)?\s*([A-Za-z0-9+/=\s]{100,})```", text, re.DOTALL)
    if code_match:
        return re.sub(r"\s+", "", code_match.group(1))
    return None


def _infer_added_name(call: ToolCall) -> str:
    if call.target_id:
        return call.target_id.replace("_", " ")
    prompt = (call.prompt or "").lower()
    for phrase in ["rustic lantern", "lantern", "cooler", "bucket", "table"]:
        if phrase in prompt:
            return phrase
    return "added object"


def _infer_shape(name: str) -> str:
    lower = name.lower()
    if "lantern" in lower:
        return "lantern"
    if any(word in lower for word in ["ball", "sphere", "circle"]):
        return "ellipse"
    return "rectangle"


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
