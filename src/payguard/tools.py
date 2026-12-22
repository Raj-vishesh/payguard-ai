"""MCP-style tool registry with explicit JSON input schemas for the Triage Agent.

Each tool is defined declaratively (name, description, JSON schema, handler) so
any LLM provider or agent protocol (such as MCP) can inspect and invoke tools safely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ToolDefinition:
    """Declarative specification for an agent-callable tool."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    def to_manifest(self) -> dict[str, Any]:
        """Serialize tool metadata in an MCP-compatible manifest format."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


class ToolRegistry:
    """Lightweight registry that validates tool names and executes handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def list_manifests(self) -> list[dict[str, Any]]:
        return [tool.to_manifest() for tool in self._tools.values()]

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name].handler(**kwargs)
