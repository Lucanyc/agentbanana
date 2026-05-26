from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .context import ContextFold
from .schemas import ActionContext, BenchmarkTurn, ImageContext, ToolCall

from .utils import image_to_data_url, robust_json


PLANNER_SYSTEM = """You are the Planner in Agent Banana.
Decompose a user's image-edit request into atomic tool calls.

Return strict JSON only:
{
  "intent": "short description",
  "tool_calls": [
    {
      "action": "add|remove|replace|adjust|undo",
      "target_id": "object id or null",
      "attribute": "color|size|material|shape|style|null",
      "value": "new value or null",
      "bbox": [x, y, w, h] or null,
      "object": {"id": "...", "name": "...", "bbox": [x,y,w,h], "color": "...", "shape": "..."} or null,
      "prompt": "localized editing prompt",
      "reason": "why this call is needed"
    }
  ]
}

Use only these atomic actions: add, remove, replace, adjust, undo.
Prefer object ids from the supplied scene state. Keep edits local.
"""


@dataclass
class PlannerConfig:
    provider: str = "oracle"
    model: str = "gpt-5-mini"
    temperature: float = 0.0


class BasePlanner:
    def plan(self, instruction: str, image_context: ImageContext, memory: ContextFold, turn: BenchmarkTurn | None = None) -> ActionContext:
        raise NotImplementedError


class OraclePlanner(BasePlanner):
    """Uses benchmark canonical commands. This is for wiring/debug runs."""

    def plan(self, instruction: str, image_context: ImageContext, memory: ContextFold, turn: BenchmarkTurn | None = None) -> ActionContext:
        if turn is None or not turn.commands:
            return RuleBasedPlanner().plan(instruction, image_context, memory, turn)
        return ActionContext(instruction=instruction, intent=instruction, tool_calls=turn.commands)


class RuleBasedPlanner(BasePlanner):
    def plan(self, instruction: str, image_context: ImageContext, memory: ContextFold, turn: BenchmarkTurn | None = None) -> ActionContext:
        text = instruction.lower()
        calls: list[ToolCall] = []
        if "undo" in text or "take back" in text or "roll back" in text:
            calls.append(ToolCall(action="undo", prompt=instruction, reason="User requested rollback."))
            return ActionContext(instruction=instruction, intent=instruction, tool_calls=calls)

        for obj in image_context.state.objects:
            if obj.name.lower() in text or obj.id.lower() in text:
                color = _mentioned_color(text)
                if color and any(word in text for word in ("color", "green", "blue", "red", "pink", "cream", "yellow", "brown")):
                    calls.append(
                        ToolCall(
                            action="adjust",
                            target_id=obj.id,
                            attribute="color",
                            value=color,
                            prompt=f"Change only the {obj.name} to {color}.",
                            reason="Detected color-adjust instruction.",
                        )
                    )
                if any(word in text for word in ("remove", "delete", "erase", "take away", "lose ")):
                    calls.append(ToolCall(action="remove", target_id=obj.id, prompt=f"Remove only the {obj.name}."))

        if any(word in text for word in ("add", "place", "put", "drop", "plop")):
            name = _added_object_name(text) or "new object"
            calls.append(
                ToolCall(
                    action="add",
                    prompt=instruction,
                    object={"id": _slug(name), "name": name, "bbox": [120, 120, 220, 180], "color": _mentioned_color(text), "shape": "rectangle"},
                    reason="Detected add/place instruction.",
                )
            )

        if "replace" in text and len(calls) == 0:
            calls.append(ToolCall(action="replace", prompt=instruction, reason="Detected replacement instruction."))

        return ActionContext(instruction=instruction, intent=instruction, tool_calls=calls)


class OpenAIPlanner(BasePlanner):
    def __init__(self, config: PlannerConfig):
        from openai import OpenAI

        self.config = config
        self.model = os.environ.get("NVIDIA_MODEL") or os.environ.get("AMPLIFIER_MODEL") or config.model
        api_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("NVIDIA_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.base_url = base_url

    def plan(self, instruction: str, image_context: ImageContext, memory: ContextFold, turn: BenchmarkTurn | None = None) -> ActionContext:
        state = image_context.state.to_dict()
        user_payload = {
            "instruction": instruction,
            "current_image": image_context.uri,
            "scene_state": state,
            "folded_memory": memory.folded_summary(),
        }
        input_parts: list[dict[str, Any]] = [
            {"type": "input_text", "text": str(user_payload)},
        ]
        uri = image_context.uri
        image_url = None
        if uri and os.path.exists(uri):
            image_url = image_to_data_url(Path(uri))
            input_parts.append({"type": "input_image", "image_url": image_url})
        try:
            if self.base_url:
                raw = self._chat_completion_plan(user_payload, image_url)
            else:
                response = self.client.responses.create(
                    model=self.model,
                    instructions=PLANNER_SYSTEM,
                    input=[{"role": "user", "content": input_parts}],
                    temperature=self.config.temperature,
                    max_output_tokens=1200,
                )
                raw = response.output_text
        except Exception as exc:
            raise RuntimeError(
                f"OpenAI-compatible planner call failed for model {self.model}. "
                "Check NVIDIA_API_KEY / OPENAI_API_KEY, base URL, and NVIDIA_MODEL / AMPLIFIER_MODEL, or rerun with --planner-provider oracle."
            ) from exc
        data = robust_json(raw)
        calls = [ToolCall.from_dict(item) for item in data.get("tool_calls", [])]
        return ActionContext(instruction=instruction, intent=data.get("intent", instruction), tool_calls=calls)

    def _chat_completion_plan(self, user_payload: dict[str, Any], image_url: str | None = None) -> str:
        user_content: str | list[dict[str, Any]]
        text = "Return valid JSON only.\n\n" + repr(user_payload)
        if image_url:
            user_content = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        else:
            user_content = text
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": PLANNER_SYSTEM},
                {"role": "user", "content": user_content},
            ],
        }
        if "gpt-5" in self.model.lower():
            kwargs["max_completion_tokens"] = 1200
        else:
            kwargs["max_tokens"] = 1200
            kwargs["temperature"] = self.config.temperature
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


def build_planner(config: PlannerConfig) -> BasePlanner:
    provider = config.provider.lower()
    if provider == "oracle":
        return OraclePlanner()
    if provider in {"rule", "rulebased", "local"}:
        return RuleBasedPlanner()
    if provider == "openai":
        return OpenAIPlanner(config)
    raise ValueError(f"Unknown planner provider: {config.provider}")


def _mentioned_color(text: str) -> str | None:
    colors = [
        "sea-foam green",
        "cream",
        "pink",
        "purple",
        "yellow",
        "orange",
        "green",
        "blue",
        "red",
        "brown",
        "white",
        "black",
        "gray",
        "grey",
    ]
    for color in colors:
        if re.search(rf"\b{re.escape(color)}\b", text):
            return color
    return None


def _added_object_name(text: str) -> str | None:
    match = re.search(r"(?:add|place|put|drop|plop)\s+(?:a|an|the|small|tiny|low|little|\s)*([a-z][a-z -]{2,32}?)(?:\s+in|\s+on|\s+at|\s+beside|,|\.|$)", text)
    if match:
        return match.group(1).strip()
    return None


def _slug(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return text or "new_object"
