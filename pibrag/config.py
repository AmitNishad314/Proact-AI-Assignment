"""Central settings so nothing is hard-coded across files."""
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

URL = "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2"

MIN_WORDS, MAX_WORDS = 200, 500

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 6

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
USE_HYBRID = False  # required pipeline is pure semantic search; hybrid is an optional extra
