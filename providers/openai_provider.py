import httpx
from typing import List, Dict, Any
from agent.types import ChatMessage
from agent.session import Session
from config import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL

class OpenAIProvider:
    def __init__(self):
        self.api_key = OPENAI_API_KEY
        self.model = OPENAI_MODEL
        self.base = OPENAI_BASE_URL

    async def chat(self, session: Session, messages: List[ChatMessage], tools_spec: List[Dict[str, Any]]):
        if not self.api_key:
            # Graceful fallback if no key is set
            content = "OpenAI API key not set. Set OPENAI_API_KEY or switch to Ollama."
            return {"role":"assistant","content":content}

        # Convert messages
        payload_msgs = [{"role":m.role, "content":m.content} for m in messages]

        # We’ll pass tool specs as system hint; you can upgrade to official tool calling as needed.
        system_hint = "You can request tools by responding with a single JSON: {\"tool_call\":{\"name\":\"tool_name\",\"arguments\":{...}}}"
        payload_msgs.insert(0, {"role":"system","content":system_hint})

        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{self.base}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": payload_msgs,
                    "temperature": 0.3,
                }
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            # Try to detect a minimal tool_call JSON object
            try:
                import json
                maybe = json.loads(text)
                if isinstance(maybe, dict) and "tool_call" in maybe:
                    return {"role":"assistant","tool_call": maybe["tool_call"]}
            except Exception:
                pass
            return {"role":"assistant","content": text}
