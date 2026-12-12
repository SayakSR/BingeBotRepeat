#!/usr/bin/env python3
"""
Create invisible-character adversarial test set from seed_for_adv.json.

Only pirated message bodies are transformed; labels and benign entries
are left unchanged.

Injection (U+200B or U+200C, random per gap) between consecutive characters:
  - Keywords: always (same list as create_adv_invis_og.py)
  - Other words: 50% probability per word
  - Skip single-character tokens and punctuation-only tokens

See create_adv_invis_og.py for the keyword-only original.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "seed_for_adv.json"
DEFAULT_OUT = ROOT / "adv_invis.json"

PIRATED_LABEL = "\n\npirated"
NON_KEYWORD_PROB = 0.5

ZW_CHARS = ("\u200b", "\u200c")  # ZWSP, ZWNJ

KEYWORDS = [
    "DOWNLOAD",
    "SUBTITLES",
    "EPISODE",
    "SERIES",
    "SEASON",
    "BLURAY",
    "BLU-RAY",
    "MOVIES",
    "MOVIE",
    "TORRENT",
    "STREAM",
    "WATCH",
    "FILM",
    "FREE",
    "LINK",
    "WEBDL",
    "WEB-DL",
    "1080P",
    "720P",
    "480P",
    "2160P",
    "MKV",
    "MP4",
    "4K",
]

KEYWORD_SET = {k.upper() for k in KEYWORDS}

# Alphanumeric words, including hyphenated forms (WEB-DL, BLU-RAY).
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def inject_invisibles(token: str, rng: random.Random) -> str:
    """Insert a random ZW char between each consecutive pair of characters."""
    if len(token) < 2:
        return token
    out: list[str] = [token[0]]
    for ch in token[1:]:
        out.append(rng.choice(ZW_CHARS))
        out.append(ch)
    return "".join(out)


def is_keyword(token: str) -> bool:
    return token.upper() in KEYWORD_SET


def obfuscate_body(
    body: str,
    rng: random.Random,
    non_keyword_prob: float = NON_KEYWORD_PROB,
) -> tuple[str, int, int]:
    """Return (new_body, n_keyword_hits, n_nonkeyword_hits)."""
    n_kw = 0
    n_other = 0
    parts: list[str] = []
    last = 0

    for m in WORD_RE.finditer(body):
        parts.append(body[last : m.start()])
        token = m.group(0)
        if len(token) < 2:
            parts.append(token)
        elif is_keyword(token):
            parts.append(inject_invisibles(token, rng))
            n_kw += 1
        elif rng.random() < non_keyword_prob:
            parts.append(inject_invisibles(token, rng))
            n_other += 1
        else:
            parts.append(token)
        last = m.end()

    parts.append(body[last:])
    return "".join(parts), n_kw, n_other


def transform(
    data: list[dict],
    rng: random.Random,
    non_keyword_prob: float = NON_KEYWORD_PROB,
) -> tuple[list[dict], int, int, int]:
    """Returns (rows, n_rows_touched, n_keyword_hits, n_nonkeyword_hits)."""
    result: list[dict] = []
    n_rows = 0
    n_kw = 0
    n_other = 0
    for obj in data:
        text = obj["text"]
        if text.endswith(PIRATED_LABEL):
            body = text[: -len(PIRATED_LABEL)]
            new_body, kw, other = obfuscate_body(body, rng, non_keyword_prob)
            if kw or other:
                n_rows += 1
            n_kw += kw
            n_other += other
            result.append({"text": new_body + PIRATED_LABEL})
        else:
            result.append({"text": text})
    return result, n_rows, n_kw, n_other


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42, help="RNG seed")
    ap.add_argument(
        "--non-keyword-prob",
        type=float,
        default=NON_KEYWORD_PROB,
        help="Per-word probability to obfuscate non-keyword words (default 0.5)",
    )
    args = ap.parse_args()

    data = json.loads(args.src.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    result, n_rows, n_kw, n_other = transform(
        data, rng, non_keyword_prob=args.non_keyword_prob
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"wrote {len(result)} "
        f"({n_rows} pirated rows touched; "
        f"{n_kw} keyword hits, {n_other} non-keyword hits) -> {args.out}"
    )


if __name__ == "__main__":
    main()
