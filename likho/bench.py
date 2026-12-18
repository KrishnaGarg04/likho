"""Benchmark prompts: the same scenes for the baseline (model writes the text) and likho."""

from __future__ import annotations

import csv
import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_CSV = "https://raw.githubusercontent.com/KrishnaGarg04/likho/main/bench/prompts.csv"


@dataclass
class BenchPrompt:
    id: str
    category: str
    surface: str  # what auto mode looks for, e.g. "signboard"
    text: str
    meaning: str
    stress: bool  # conjuncts or tricky vowel signs
    scene: str  # scene description with no text in it

    @property
    def baseline_prompt(self) -> str:
        """Asks the model to write the text itself (what models fail at today)."""
        return f'{self.scene}, the {self.surface} reads "{self.text}"'


def load_prompts(source: str | Path | None = None) -> list[BenchPrompt]:
    """From a local CSV path, a URL, or (default) the repo's bench/prompts.csv."""
    local = Path(__file__).resolve().parent.parent / "bench" / "prompts.csv"
    source = source or (local if local.exists() else REPO_CSV)
    if str(source).startswith("http"):
        raw = urllib.request.urlopen(str(source)).read().decode("utf-8")
    else:
        raw = Path(source).read_text(encoding="utf-8")
    return [BenchPrompt(r["id"], r["category"], r["surface"], r["text"], r["meaning"], r["stress"] == "1",
                        r["scene"]) for r in csv.DictReader(io.StringIO(raw))]
