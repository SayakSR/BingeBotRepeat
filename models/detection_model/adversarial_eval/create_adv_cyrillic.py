#!/usr/bin/env python3
"""
Create Cyrillic-homoglyph adversarial test set from seed_for_adv.json.

Only pirated message bodies are transformed; labels and benign entries
are left unchanged.

CYRILLIC_MAP:
  A->А  B->В  E->Є  N->П  W->Ш  O->Ѳ  V->Ѵ
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "seed_for_adv.json"
DEFAULT_OUT = ROOT / "adv_cyrillic.json"

CYRILLIC_MAP = {
    "A": "А",
    "B": "В",
    "E": "Є",
    "N": "П",
    "W": "Ш",
    "O": "Ѳ",
    "V": "Ѵ",
}

PIRATED_LABEL = "\n\npirated"


def apply_map(text: str, char_map: dict[str, str]) -> str:
    return "".join(char_map.get(c, c) for c in text)


def transform(data: list[dict], char_map: dict[str, str]) -> tuple[list[dict], int]:
    result: list[dict] = []
    n = 0
    for obj in data:
        text = obj["text"]
        if text.endswith(PIRATED_LABEL):
            body = text[: -len(PIRATED_LABEL)]
            result.append({"text": apply_map(body, char_map) + PIRATED_LABEL})
            n += 1
        else:
            result.append({"text": text})
    return result, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    data = json.loads(args.src.read_text(encoding="utf-8"))
    result, n = transform(data, CYRILLIC_MAP)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {len(result)} ({n} transformed) -> {args.out}")


if __name__ == "__main__":
    main()
