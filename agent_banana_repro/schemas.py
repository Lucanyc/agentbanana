from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


ActionName = Literal["add", "remove", "replace", "adjust", "undo"]


@dataclass
class ObjectState:
    id: str
    name: str
    bbox: list[int]
    color: str | None = None
    size: str | None = None
    material: str | None = None
    shape: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObjectState":
        known = {k: data.get(k) for k in ("id", "name", "bbox", "color", "size", "material", "shape")}
        attrs = dict(data.get("attributes") or {})
        for key, value in data.items():
            if key not in known and key != "attributes":
                attrs.setdefault(key, value)
        return cls(attributes=attrs, **known)

    def attr(self, name: str) -> Any:
        if hasattr(self, name):
            value = getattr(self, name)
            if value is not None:
                return value
        return self.attributes.get(name)

    def set_attr(self, name: str, value: Any) -> None:
        if hasattr(self, name):
            setattr(self, name, value)
        else:
            self.attributes[name] = value

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data = {k: v for k, v in data.items() if v is not None and v != {}}
        return data


@dataclass
class SceneState:
    objects: list[ObjectState] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SceneState":
        if not data:
            return cls()
        return cls(objects=[ObjectState.from_dict(obj) for obj in data.get("objects", [])])

    def copy(self) -> "SceneState":
        return SceneState.from_dict(self.to_dict())

    def get(self, object_id: str) -> ObjectState | None:
        for obj in self.objects:
            if obj.id == object_id or obj.name == object_id:
                return obj
        return None

    def remove(self, object_id: str) -> ObjectState | None:
        for idx, obj in enumerate(self.objects):
            if obj.id == object_id or obj.name == object_id:
                return self.objects.pop(idx)
        return None

    def upsert(self, obj: ObjectState) -> None:
        old = self.get(obj.id)
        if old is None:
            self.objects.append(obj)
            return
        self.objects[self.objects.index(old)] = obj

    def to_dict(self) -> dict[str, Any]:
        return {"objects": [obj.to_dict() for obj in self.objects]}


@dataclass
class ToolCall:
    action: ActionName
    target_id: str | None = None
    prompt: str = ""
    attribute: str | None = None
    value: Any = None
    bbox: list[int] | None = None
    object: dict[str, Any] | None = None
    reason: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            action=data["action"],
            target_id=data.get("target_id") or data.get("target"),
            prompt=data.get("prompt", ""),
            attribute=data.get("attribute"),
            value=data.get("value"),
            bbox=data.get("bbox"),
            object=data.get("object"),
            reason=data.get("reason", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None and v != ""}


@dataclass
class ImageContext:
    uri: str
    description: str = ""
    parent_uri: str | None = None
    transform: str = "source"
    state: SceneState = field(default_factory=SceneState)

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "description": self.description,
            "parent_uri": self.parent_uri,
            "transform": self.transform,
            "state": self.state.to_dict(),
        }


@dataclass
class ToolContext:
    tool_name: str
    tool_call: ToolCall
    input_uri: str
    output_uri: str
    thought: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_call": self.tool_call.to_dict(),
            "input_uri": self.input_uri,
            "output_uri": self.output_uri,
            "thought": self.thought,
            "diagnostics": self.diagnostics,
        }


@dataclass
class ActionContext:
    instruction: str
    intent: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    image_uris: list[str] = field(default_factory=list)
    verifier_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "intent": self.intent,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "image_uris": self.image_uris,
            "verifier_score": self.verifier_score,
        }


@dataclass
class BenchmarkTurn:
    instruction: str
    target_state: SceneState
    commands: list[ToolCall] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkTurn":
        return cls(
            instruction=data["instruction"],
            target_state=SceneState.from_dict(data.get("target_state")),
            commands=[ToolCall.from_dict(cmd) for cmd in data.get("commands", [])],
        )


@dataclass
class BenchmarkSession:
    session_id: str
    image_path: Path
    initial_state: SceneState
    turns: list[BenchmarkTurn]
    metadata: dict[str, Any] = field(default_factory=dict)

