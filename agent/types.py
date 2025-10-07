from pydantic import BaseModel

class ChatMessage(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str
