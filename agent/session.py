import json
from typing import List
from pathlib import Path
from .types import ChatMessage
from config import SESSIONS_DIR

class Session:
    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.path = SESSIONS_DIR / f"{session_id}.json"
        self.messages: List[ChatMessage] = []
        self.load()

    def add(self, role: str, content: str):
        self.messages.append(ChatMessage(role=role, content=content))
        self.save()

    def save(self):
        data = [m.model_dump() for m in self.messages]
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self):
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.messages = [ChatMessage(**m) for m in raw]
        else:
            self.messages = []
