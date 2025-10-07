from typing import Dict, Callable, Any, List
from pydantic import BaseModel, ValidationError

class ToolSpec(BaseModel):
    name: str
    description: str
    schema: Dict[str, Any]  # JSON schema-like hint for args

class ToolRuntime:
    def __init__(self):
        self._tools: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
        self._specs: List[ToolSpec] = []

    def register(self, name: str, description: str, schema: Dict[str, Any]):
        def decorator(fn: Callable[[Dict[str, Any]], Any]):
            self._tools[name] = fn
            self._specs.append(ToolSpec(name=name, description=description, schema=schema))
            return fn
        return decorator

    def specs(self):
        return [s.model_dump() for s in self._specs]

    def call(self, name: str, arguments: Dict[str, Any]):
        if name not in self._tools:
            return {"error": f"Unknown tool '{name}'."}
        try:
            return self._tools[name](arguments or {})
        except ValidationError as e:
            return {"error": f"Invalid arguments: {e}"}
        except Exception as e:
            return {"error": f"Tool error: {e}"}
