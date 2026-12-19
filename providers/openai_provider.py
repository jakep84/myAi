"""OpenAI Chat Completions with native function calls and SSE streaming."""
import json
import httpx
from agent.types import ChatMessage
from config import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL
from providers.common import ProviderError, calls_from_wire, openai_message, check_openai_finish


class OpenAIProvider:
    def __init__(self, *, api_key=OPENAI_API_KEY, model=OPENAI_MODEL,
                 base=OPENAI_BASE_URL, transport=None):
        self.api_key, self.model, self.base = api_key, model, base.rstrip("/")
        self.transport = transport

    async def chat(self, messages, tools_spec, *, on_text=None):
        if not self.api_key:
            raise ProviderError("Set OPENAI_API_KEY in .env or select Ollama.")
        payload = {"model": self.model, "messages": [openai_message(m) for m in messages],
                   "stream": on_text is not None}
        if tools_spec:
            payload["tools"] = tools_spec
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base}/chat/completions"
        async with httpx.AsyncClient(timeout=120, transport=self.transport) as client:
            if on_text is None:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                check_openai_finish(choice.get("finish_reason"))
                msg = choice["message"]
                return ChatMessage(role="assistant", content=msg.get("content") or "",
                                   tool_calls=calls_from_wire(msg.get("tool_calls")))
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                chunks, calls, reason = [], {}, None
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    if "error" in event:
                        raise ProviderError("OpenAI reported a streaming error.")
                    for choice in event.get("choices", []):
                        if choice.get("index", 0) != 0:
                            continue
                        reason = choice.get("finish_reason") or reason
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            chunks.append(delta["content"])
                            on_text(delta["content"])
                        for call in delta.get("tool_calls") or []:
                            entry = calls.setdefault(call["index"], {"id": "", "function": {
                                "name": "", "arguments": ""}})
                            entry["id"] += call.get("id") or ""
                            fn = call.get("function") or {}
                            entry["function"]["name"] += fn.get("name") or ""
                            entry["function"]["arguments"] += fn.get("arguments") or ""
                check_openai_finish(reason)
                return ChatMessage(role="assistant", content="".join(chunks),
                                   tool_calls=calls_from_wire([calls[i] for i in sorted(calls)]))
