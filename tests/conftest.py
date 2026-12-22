"""Tests run without Ollama: FAKE_MODELS swaps in simple stand-ins. Set before app is imported."""
import os
import tempfile

os.environ["FAKE_MODELS"] = "1"
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["MIN_SIM"] = "0.2"  # the fake embedder has a different score range

from pathlib import Path

if not (Path(__file__).parent.parent / "samples" / "Sound.pdf").exists():
    raise SystemExit("Put the chapter at samples/Sound.pdf first (see README, section 1).")
