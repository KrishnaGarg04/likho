# Contributing to likho

Thanks for helping! Small, focused pull requests are easiest to review.

## Setup

```bash
git clone https://github.com/KrishnaGarg04/likho && cd likho
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q && ruff check .
```

If `test_raqm_available` fails, install libraqm (`sudo apt-get install -y libraqm0`) and reinstall Pillow.

## Easy ways to help

- **Fonts:** add an open-licensed (OFL) font for a script, with its licence file, to `likho/fonts/`.
- **Benchmark prompts:** add rows to `bench/prompts.csv`. Text must be spelled correctly; mark `stress=1` if it has conjuncts or tricky vowel signs.
- **New scripts:** Bengali, Gujarati, Tamil, Telugu, Kannada. Start with a font and shaping tests.

## Rules

- Every new feature comes with a test.
- Only open-licensed fonts, models and data.
- Be kind in issues and reviews.
