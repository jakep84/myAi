"""Explicit registry with JSON Schema validation and approval before execution."""
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable
from jsonschema import Draft202012Validator

log = logging.getLogger(__name__)
Approval = Callable[[str, dict], bool]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict


class ToolRuntime:
    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._specs: dict[str, ToolSpec] = {}
        self._validators: dict[str, Draft202012Validator] = {}

    def register(self, name: str, description: str, schema: dict):
        if name in self._tools:
            raise ValueError(f"Duplicate tool: {name}")
        Draft202012Validator.check_schema(schema)

        def decorator(fn):
            self._tools[name] = fn
            self._specs[name] = ToolSpec(name, description, schema)
            self._validators[name] = Draft202012Validator(schema)
            return fn
        return decorator

    def specs(self):
        return [{"type": "function", "function": {
            "name": s.name, "description": s.description, "parameters": s.schema
        }} for s in self._specs.values()]

    def call(self, name: str, arguments: str | dict, *, approve: Approval | None = None):
        if name not in self._tools:
            return {"error": "Unknown tool."}
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
        except (ValueError, TypeError):
            return {"error": "Tool arguments must be valid JSON."}
        if not isinstance(args, dict):
            return {"error": "Tool arguments must be an object."}
        error = next(self._validators[name].iter_errors(args), None)
        if error:
            field = ".".join(map(str, error.path)) or "arguments"
            return {"error": f"Invalid tool arguments at {field}: {error.validator} validation failed."}
        if approve is None or not approve(name, args):
            log.info("Denied tool: %s", name)
            return {"error": "Tool execution was not approved."}
        try:
            result = self._tools[name](args)
            log.info("Completed tool: %s", name)
            return result
        except (ValueError, OSError) as exc:
            log.warning("Tool failed: %s (%s)", name, type(exc).__name__)
            return {"error": str(exc) if isinstance(exc, ValueError) else "File operation failed."}
        except Exception as exc:
            log.warning("Tool failed: %s (%s)", name, type(exc).__name__)
            return {"error": f"Tool failed ({type(exc).__name__})."}
