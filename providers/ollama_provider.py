"""Ollama /api/chat with native tools and NDJSON streaming."""
import json
import httpx
from agent.types import ChatMessage
from config import OLLAMA_BASE_URL, OLLAMA_MODEL
from providers.common import ProviderError, calls_from_wire, ollama_message


class OllamaProvider:
    def __init__(self, *, model=OLLAMA_MODEL, base=OLLAMA_BASE_URL, transport=None):
        self.base, self.model, self.transport = base.rstrip("/"), model, transport

    async def chat(self, messages, tools_spec, *, on_text=None):
        payload = {"model": self.model, "messages": [ollama_message(m) for m in messages],
                   "stream": on_text is not None, "options": {"temperature": 0.3}}
        if tools_spec:
            payload["tools"] = tools_spec
        url = f"{self.base}/api/chat"
        async with httpx.AsyncClient(timeout=120, transport=self.transport) as client:
            if on_text is None:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                event = response.json()
                if event.get("error") or not event.get("done"):
                    raise ProviderError("Ollama returned an incomplete response.")
                if event.get("done_reason") not in (None, "stop"):
                    raise ProviderError("Ollama did not finish normally.")
                msg = event["message"]
                return ChatMessage(role="assistant", content=msg.get("content") or "",
                                   thinking=msg.get("thinking"), tool_calls=calls_from_wire(msg.get("tool_calls")))
            async with client.stream("POST", url, json=payload) as response:
                response.raise_for_status()
                text, thinking, calls = [], [], []
                done = False
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise ProviderError("Ollama reported a streaming error.")
                    msg = event.get("message") or {}
                    if msg.get("content"):
                        text.append(msg["content"])
                        on_text(msg["content"])
                    if msg.get("thinking"):
                        thinking.append(msg["thinking"])
                    calls.extend(msg.get("tool_calls") or [])
                    if event.get("done"):
                        if event.get("done_reason") not in (None, "stop"):
                            raise ProviderError("Ollama did not finish normally.")
                        done = True
                        break
                if not done:
                    raise ProviderError("Ollama stream ended before completion.")
                return ChatMessage(role="assistant", content="".join(text),
                                   thinking="".join(thinking) or None, tool_calls=calls_from_wire(calls))
