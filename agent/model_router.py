from config import MODEL_PROVIDER
from providers.openai_provider import OpenAIProvider
from providers.ollama_provider import OllamaProvider


class ModelRouter:
    def __init__(self, provider=MODEL_PROVIDER):
        if provider == "openai":
            self.client = OpenAIProvider()
        elif provider == "ollama":
            self.client = OllamaProvider()
        else:
            raise ValueError("MODEL_PROVIDER must be 'ollama' or 'openai'.")

    async def chat(self, messages, tools_spec, *, on_text=None):
        return await self.client.chat(messages, tools_spec, on_text=on_text)
