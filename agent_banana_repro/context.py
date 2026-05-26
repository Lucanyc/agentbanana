from __future__ import annotations

from dataclasses import dataclass, field

from .schemas import ActionContext, ImageContext, ToolContext


@dataclass
class ContextFold:
    """Hierarchical memory matching the paper's Image/Tool/Action contexts."""

    images: dict[str, ImageContext] = field(default_factory=dict)
    tool_contexts: list[ToolContext] = field(default_factory=list)
    action_contexts: list[ActionContext] = field(default_factory=list)

    def add_image(self, ctx: ImageContext) -> None:
        self.images[ctx.uri] = ctx

    def add_tool(self, ctx: ToolContext) -> None:
        self.tool_contexts.append(ctx)

    def commit_action(self, ctx: ActionContext) -> None:
        self.action_contexts.append(ctx)

    def latest_image(self) -> ImageContext:
        if not self.images:
            raise RuntimeError("ContextFold has no images")
        latest_uri = next(reversed(self.images))
        return self.images[latest_uri]

    def folded_summary(self) -> dict:
        return {
            "image_graph": [image.to_dict() for image in self.images.values()],
            "actions": [action.to_dict() for action in self.action_contexts],
        }

    def execution_window(self, keep_last: int = 3) -> list[dict]:
        return [ctx.to_dict() for ctx in self.tool_contexts[-keep_last:]]
