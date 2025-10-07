from typing import List, Dict, Any
from agent.types import ChatMessage
from providers.openai_provider import OpenAIProvider
from providers.ollama_provider import OllamaProvider
from agent.session import Session
from config import MODEL_PROVIDER


class ModelRouter:
    def __init__(self):
        if MODEL_PROVIDER == "openai":
            self.client = OpenAIProvider()
        else:
            self.client = OllamaProvider()

    async def chat(self, session: Session, messages: List[ChatMessage], tools_spec: List[Dict[str, Any]]):
        """
        Returns a dict:
          {"role":"assistant","content": "..."}
        Optionally your provider can return tool calls in a simple format:
          {"role":"assistant","tool_call":{"name":"tool_name","arguments":{...}}}
        """
        return await self.client.chat(session, messages, tools_spec)
