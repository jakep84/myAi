from pathlib import Path
from dotenv import load_dotenv
import os

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
OUTPUTS_DIR = DATA_DIR / "outputs"

def ensure_dir(p: Path):
    if p.exists() and p.is_file():
        # don’t silently delete; rename so user can inspect
        p.rename(p.with_suffix(p.suffix + ".bak"))
    p.mkdir(parents=True, exist_ok=True)

for d in (DATA_DIR, SESSIONS_DIR, OUTPUTS_DIR):
    ensure_dir(d)

load_dotenv(override=False)


MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama").lower()
# Ollama
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
