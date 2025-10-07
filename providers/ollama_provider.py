import httpx
from typing import List, Dict, Any
from agent.types import ChatMessage
from agent.session import Session
from config import OLLAMA_BASE_URL, OLLAMA_MODEL

class OllamaProvider:
    def __init__(self):
        self.base = OLLAMA_BASE_URL
        self.model = OLLAMA_MODEL

    async def chat(self, session, messages: List[ChatMessage], tools_spec: List[Dict[str, Any]]):
        # Turn chat into a single prompt with a lightweight tool hint
        sys = "You can request tools by returning JSON: {\"tool_call\":{\"name\":\"tool_name\",\"arguments\":{...}}}"
        prompt = sys + "\n\n"
        for m in messages:
            prompt += f"{m.role.upper()}: {m.content}\n"
        prompt += "ASSISTANT:"

        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{self.base}/api/generate",
                json={"model": self.model, "prompt": prompt, "temperatur": 0.3, "stream": False}
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("response","")
            # Try to parse tool request
            try:
                import json
                maybe = json.loads(text)
                if isinstance(maybe, dict) and "tool_call" in maybe:
                    return {"role":"assistant","tool_call": maybe["tool_call"]}
            except Exception:
                pass
            return {"role":"assistant","content": text}
