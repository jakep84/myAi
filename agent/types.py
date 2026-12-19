"""Provider-independent conversation and tool-call types."""
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str = Field(default_factory=lambda: "call_" + uuid4().hex)
    name: str
    arguments: str  # Preserve provider JSON, even if malformed.


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    thinking: str | None = None
