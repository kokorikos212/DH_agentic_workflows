"""Dynamic tool registry for the agentic harness.

Tools are plain typed Python functions decorated with :func:`tool`. The
decorator inspects each function's signature and builds a Pydantic parameter
model on the fly; every invocation is validated against that model before
the function runs. The registry also renders an Anthropic-compatible tool
manifest (name / description / JSON input schema) for LLM consumption.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, create_model, ValidationError


class ToolSpec(BaseModel):
    """Metadata + validation model for one registered tool."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    function: Callable
    params_model: type[BaseModel]

    def manifest_entry(self) -> dict:
        """Render an Anthropic Messages-API tool definition."""
        schema = self.params_model.model_json_schema()
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": schema.get("properties", {}),
                "required": schema.get("required", []),
            },
        }

    def validate(self, arguments: dict) -> BaseModel:
        """Validate raw arguments against the dynamic parameter model."""
        return self.params_model.model_validate(arguments or {})

    def invoke(self, arguments: dict) -> Any:
        """Validate and call the wrapped function."""
        params = self.validate(arguments)
        return self.function(**params.model_dump())


def _params_model_from_signature(func: Callable) -> type[BaseModel]:
    """Build a Pydantic model from a function's signature.

    Each parameter becomes a field with its type annotation and default.
    Parameters without a default are required (`...`).
    """
    signature = inspect.signature(func)
    fields: dict[str, Any] = {}
    for param_name, param in signature.parameters.items():
        if param_name in ("self", "cls"):
            continue
        annotation = (
            param.annotation
            if param.annotation is not inspect.Parameter.empty
            else Any
        )
        default = (
            param.default
            if param.default is not inspect.Parameter.empty
            else ...
        )
        fields[param_name] = (annotation, default)
    return create_model(f"{func.__name__.title()}Params", **fields)


class ToolRegistry:
    """Holds registered tools and dispatches validated invocations."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        self._tools[spec.name] = spec
        return spec

    def tool(self, name: Optional[str] = None,
             description: Optional[str] = None) -> Callable:
        """Decorator: register a function as a harness tool.

        The description defaults to the function's docstring; the name
        defaults to the function's own name.
        """

        def decorator(func: Callable) -> Callable:
            spec = ToolSpec(
                name=name or func.__name__,
                description=description or (inspect.getdoc(func) or ""),
                function=func,
                params_model=_params_model_from_signature(func),
            )
            self.register(spec)
            return func

        return decorator

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(
                f"Unknown tool '{name}'. Available: {sorted(self._tools)}"
            )
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def manifest(self) -> list[dict]:
        """List of Anthropic tool definitions, in registration order."""
        return [spec.manifest_entry() for spec in self._tools.values()]

    def invoke(self, name: str, arguments: dict) -> Any:
        """Validate arguments against the tool's Pydantic model and call it."""
        try:
            return self.get(name).invoke(arguments)
        except ValidationError as e:
            raise ValueError(
                f"Invalid arguments for tool '{name}': {e}"
            ) from e


# Module-level singleton and decorator convenience:
# `from agent.registry import registry, tool`.
registry = ToolRegistry()
tool = registry.tool
