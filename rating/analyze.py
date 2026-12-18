"""Score the blind human rating.

Usage:
    python rating/analyze.py responses.csv rating_key.csv [--fluent-only]

responses.csv: the Google Sheet of form responses, downloaded as CSV (File -> Download -> .csv).
rating_key.csv: written by the notebook's export cell; maps r01, r02, ... to system and prompt.

Prints, per system: how often raters could read the text clearly, how natural it looked (1-5, with a
95% bootstrap interval), and how likho compares with SDXL on the same prompts. Writes rating_results.csv.
"""

from __future__ import annotations

import argparse
import re
import sys

import numpy as np
import pandas as pd

QUESTION = re.compile(r"^\[(\d+)\]\s*(Legibility|Naturalness)")
LEGIBILITY = {"Yes": 2, "With effort": 1, "No": 0}  # matched on the English start of each choice
FLUENCY_COLUMN = "How well do you read Hindi"


def legibility_score(answer: str) -> float:
    for prefix, value in LEGIBILITY.items():
        if str(answer).strip().startswith(prefix):
            return value
    return np.nan


def tidy(responses: pd.DataFrame, key: pd.DataFrame, fluent_only: bool = False) -> pd.DataFrame:
    """One row per (rater, image) with legibility (0-2) and naturalness (1-5), joined with the key."""
    fluency_col = next((c for c in responses.columns if c.startswith(FLUENCY_COLUMN)), None)
    if fluent_only and fluency_col:
        responses = responses[~responses[fluency_col].astype(str).str.startswith("A little")]
    records = []
    for rater, row in responses.reset_index(drop=True).iterrows():
        per_image: dict[int, dict] = {}
        for col, value in row.items():
            m = QUESTION.match(str(col))
            if not m:
                continue
            k, kind = int(m.group(1)), m.group(2)
            entry = per_image.setdefault(k, {"rater": rater, "image": f"r{k:02d}"})
            if kind == "Legibility":
                entry["legibility"] = legibility_score(value)
            else:
                entry["naturalness"] = pd.to_numeric(value, errors="coerce")
        records.extend(per_image.values())
    long = pd.DataFrame(records)
    if long.empty:
        raise SystemExit("no rating columns found: is this the form's responses CSV?")
    return long.merge(key, on="image", how="left")


def bootstrap_ci(values: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    out = []
    for system, g in long.groupby("system"):
        lo, hi = bootstrap_ci(g["naturalness"].to_numpy(float))
        out.append({
            "system": system,
            "ratings": len(g),
            "clearly_legible_%": round(100 * (g["legibility"] == 2).mean(), 1),
            "legible_%": round(100 * (g["legibility"] >= 1).mean(), 1),
            "naturalness_mean": round(g["naturalness"].mean(), 2),
            "naturalness_95ci": f"{lo:.2f}-{hi:.2f}",
        })
    return pd.DataFrame(out)


def paired(long: pd.DataFrame, a: str = "likho", b: str = "sdxl") -> pd.DataFrame:
    """Per prompt: mean naturalness and clear-legibility for each system, and the difference."""
    per = long.groupby(["prompt_id", "text", "system"]).agg(
        naturalness=("naturalness", "mean"), clearly_legible=("legibility", lambda s: (s == 2).mean())
    ).unstack("system")
    per.columns = [f"{m}_{s}" for m, s in per.columns]
    if f"naturalness_{a}" in per and f"naturalness_{b}" in per:
        per["naturalness_diff"] = per[f"naturalness_{a}"] - per[f"naturalness_{b}"]
    return per.reset_index()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("responses")
    ap.add_argument("key")
    ap.add_argument("--fluent-only", action="store_true", help="drop raters who read Hindi only 'a little'")
    args = ap.parse_args(argv)

    responses = pd.read_csv(args.responses)
    key = pd.read_csv(args.key, dtype={"prompt_id": str})
    long = tidy(responses, key, args.fluent_only)
    raters = long["rater"].nunique()
    print(f"{raters} raters, {len(long)} ratings\n")
    summary = summarize(long)
    print(summary.to_string(index=False))
    per = paired(long)
    if "naturalness_diff" in per:
        diff = per["naturalness_diff"].dropna().to_numpy()
        lo, hi = bootstrap_ci(diff)
        wins = int((diff > 0).sum())
        print(f"\nlikho minus SDXL naturalness per prompt: mean {diff.mean():+.2f} (95% CI {lo:+.2f} to {hi:+.2f}); "
              f"likho rated higher on {wins} of {len(diff)} prompts")
    per.to_csv("rating_results.csv", index=False)
    print("\nper-prompt table -> rating_results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
