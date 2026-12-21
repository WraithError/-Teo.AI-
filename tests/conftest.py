import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("ai/transformer", "ai/tokenizer", "ai/training", "tools", "app/backend"):
    sys.path.insert(0, str(ROOT / sub))
