"""rating/analyze.py on a tiny synthetic set of form responses."""

import importlib.util
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
SCRIPT = Path(__file__).parent.parent / "rating" / "analyze.py"
if not SCRIPT.exists():  # the rating kit lives in the repo, not in the released package
    pytest.skip("rating/analyze.py not present", allow_module_level=True)
spec = importlib.util.spec_from_file_location("analyze", SCRIPT)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

LEG = ["Yes, clearly / हाँ", "With effort / मुश्किल से", "No, or it is not real Hindi / नहीं"]


def test_tidy_and_summarize():
    key = pd.DataFrame([{"image": "r01", "prompt_id": "1", "text": "a", "system": "likho"},
                        {"image": "r02", "prompt_id": "1", "text": "a", "system": "sdxl"}])
    responses = pd.DataFrame([
        {"Timestamp": "t", "How well do you read Hindi (Devanagari)? / x": "Fluently / y",
         "[1] Legibility: can you read": LEG[0], "[1] Naturalness: does": 5,
         "[2] Legibility: can you read": LEG[2], "[2] Naturalness: does": 1},
        {"Timestamp": "t", "How well do you read Hindi (Devanagari)? / x": "A little / z",
         "[1] Legibility: can you read": LEG[1], "[1] Naturalness: does": 3,
         "[2] Legibility: can you read": LEG[2], "[2] Naturalness: does": 2},
    ])
    long = analyze.tidy(responses, key)
    assert len(long) == 4 and set(long.system) == {"likho", "sdxl"}
    s = analyze.summarize(long).set_index("system")
    assert s.loc["likho", "clearly_legible_%"] == 50.0 and s.loc["likho", "legible_%"] == 100.0
    assert s.loc["sdxl", "naturalness_mean"] == 1.5
    fluent = analyze.tidy(responses, key, fluent_only=True)
    assert fluent["rater"].nunique() == 1
    per = analyze.paired(long)
    assert per.loc[0, "naturalness_diff"] == pytest.approx(4.0 - 1.5)
