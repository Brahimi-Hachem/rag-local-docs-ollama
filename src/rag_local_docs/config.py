"""Default settings. Everything is overridable from the CLI."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"
EVAL_DIR = ROOT / "eval"


@dataclass(frozen=True)
class Settings:
    embed_model: str = "bge-m3"
    gen_model: str = "qwen3:14b"  # candidate: the system being evaluated
    judge_model: str = "gpt-oss:20b"  # must be different from and larger than gen_model
    top_k: int = 5
    max_chars: int = 1200  # chunk size, chosen from 800/1200/1600
    min_chars: int = 300  # do not start a new chunk at a heading below this size
