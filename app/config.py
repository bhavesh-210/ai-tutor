"""All settings in one place. Every value can be overridden with an environment variable,
so tuning never means editing code. The defaults come from measurements (see README)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # so the app works from any folder

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline stand-ins, used by pytest

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.63"))  # best chunk below this => refuse
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.72"))  # best image below this => no image
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
