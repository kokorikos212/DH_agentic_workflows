"""Base class for agent tools.

Each tool owns three things in one place:
  • ``args_schema`` — a Pydantic model that auto-generates the JSON schema
    sent to the OpenAI-compatible provider (no hand-written schema drift),
  • ``run()`` — the sandboxed execution hook calling the backend engines,
  • ``name`` / ``description`` — the metadata shown to the LLM.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict

from pydantic import BaseModel


class BaseAgentTool(ABC):
    """Minimal contract every studio agent tool implements."""

    name: str = ""
    description: str = ""
    args_schema: type[BaseModel] = BaseModel

    @abstractmethod
    def run(self, user: str, project: str, **kwargs: Any) -> str:
        """Execute the tool within the user/project sandbox."""

    def to_openai_tool(self) -> Dict[str, Any]:
        """Auto-generate the function definition for the provider."""
        schema = self.args_schema.model_json_schema()
        schema.pop("additionalProperties", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }
