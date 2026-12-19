"""Atomic local JSON sessions. The v0.1 message format still loads."""
import json
import os
import re
import tempfile
from pathlib import Path

from agent.types import ChatMessage
from config import SESSIONS_DIR

SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")


class Session:
    def __init__(self, session_id: str = "default", directory: Path = SESSIONS_DIR):
        if not SAFE_ID.fullmatch(session_id):
            raise ValueError("Session ID must be 1-80 letters, numbers, '_' or '-'.")
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory.resolve() / f"{session_id}.json"
        if self.path.is_symlink():
            raise ValueError("Symbolic-link session files are not supported.")
        self.messages: list[ChatMessage] = []
        self.load()

    def load(self):
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("Session must contain a list of messages.")
            self.messages = [ChatMessage.model_validate(m) for m in raw]

    def extend(self, messages: list[ChatMessage]):
        updated = [*self.messages, *messages]
        # Save a complete turn before changing in-memory history.
        fd, tmp = tempfile.mkstemp(prefix=".session-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump([m.model_dump(exclude_none=True, exclude_defaults=True) for m in updated],
                          f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        self.messages = updated

    def add(self, role: str, content: str):
        self.extend([ChatMessage(role=role, content=content)])
