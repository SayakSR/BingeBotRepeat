#!/usr/bin/env python3
"""
Populate ``posts.translated_en`` in ``common/hydrated_channels.sqlite``.

- Adds a ``translated_en`` column if missing.
- For each non-empty ``text`` row: if the text is already English, copies it
  into ``translated_en``; otherwise translates to English via a local Ollama
  model (default: ``translategemma:12b``).
- Non-English rows are sent in batches (default: 20 posts per API request).

  python drivers/translation_layer.py
  python drivers/translation_layer.py --input common/hydrated_channels.sqlite --resume
  python drivers/translation_layer.py --limit 100 --batch-size 20 --ollama-host http://127.0.0.1:11434

Requires: pip install ollama langdetect (see requirements.txt).
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent


def _common_dir() -> Path:
    return _REPO_ROOT / "common"


def default_hydrated_db() -> Path:
    return _common_dir() / "hydrated_channels.sqlite"


def _posts_column_names(con: sqlite3.Connection) -> list[str]:
    cur = con.execute("PRAGMA table_info(posts)")
    return [str(r[1]) for r in cur.fetchall()]


def ensure_translated_en_column(con: sqlite3.Connection) -> None:
    names = set(_posts_column_names(con))
    if "translated_en" not in names:
        con.execute("ALTER TABLE posts ADD COLUMN translated_en TEXT")
        con.commit()


def is_probably_english(text: str) -> bool:
    """Heuristic + langdetect; on ambiguity prefer False (translate)."""
    t = text.strip()
    if not t:
        return True

    try:
        from langdetect import LangDetectException, detect_langs
    except ImportError as e:
        raise SystemExit(
            "langdetect is required for English detection. "
            f"Install with: pip install langdetect ({e})"
        ) from e

    try:
        scores = detect_langs(t)
    except LangDetectException:
        return False

    if not scores:
        return False

    top = max(scores, key=lambda x: x.prob)
    if top.lang != "en":
        return False

    # Prefer translating mixed or uncertain snippets
    if top.prob < 0.85 and len(t) > 40:
        second = sorted(scores, key=lambda x: x.prob, reverse=True)
        if len(second) > 1 and second[1].prob > 0.15:
            return False

    return True


def translate_to_english(client: object, model: str, text: str) -> str:
    prompt = (
        "Translate the following into natural English. "
        "Reply with only the English text, no labels or explanation.\n\n"
        f"{text}"
    )
    resp = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    msg = resp.get("message") or {}
    out = str(msg.get("content") or "").strip()
    if not out:
        raise RuntimeError("Ollama returned an empty translation")
    return out


def _parse_batch_translations(raw: str, n: int) -> list[str]:
    """Expect <<<1>>> ... <<<n>>> delimited blocks (body may be multiline)."""
    out_map: dict[int, str] = {}
    for m in re.finditer(
        r"<<<\s*(\d+)\s*>>>\s*(.*?)(?=<<<\s*\d+\s*>>>|\Z)",
        raw,
        flags=re.DOTALL,
    ):
        k = int(m.group(1))
        if 1 <= k <= n:
            out_map[k] = m.group(2).strip()

    if len(out_map) != n:
        raise ValueError(
            f"batch parse: want {n} <<<i>>> blocks, found {len(out_map)}"
        )
    for i in range(1, n + 1):
        if i not in out_map or not out_map[i]:
            raise ValueError(f"batch parse: missing or empty block {i}")
    return [out_map[i] for i in range(1, n + 1)]


def translate_batch_to_english(
    client: object, model: str, texts: list[str]
) -> list[str]:
    """One Ollama request for len(texts) posts; raises if response cannot be parsed."""
    n = len(texts)
    if n == 0:
        return []
    if n == 1:
        return [translate_to_english(client, model, texts[0])]

    blocks = "\n\n".join(f"### Post {i}\n{texts[i - 1]}" for i in range(1, n + 1))
    prompt = (
        "You translate social/Telegram posts into natural English.\n\n"
        f"{blocks}\n\n"
        f"There are {n} posts (numbers 1–{n}).\n"
        "For each post i, output exactly one section: a line containing only <<<i>>> "
        "then on the following lines the English translation only (no label lines).\n"
        f"Output sections <<<1>>> through <<<{n}>>> in order. "
        "Do not add any text before <<<1>>> or after <<<{n}>>>'s translation."
    )
    resp = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    msg = resp.get("message") or {}
    raw = str(msg.get("content") or "").strip()
    if not raw:
        raise RuntimeError("Ollama returned an empty batch translation")
    return _parse_batch_translations(raw, n)


def translate_batch_with_fallback(
    client: object, model: str, texts: list[str]
) -> list[str]:
    """Batch request; on parse failure, translate each item with a single-request call."""
    n = len(texts)
    if n == 0:
        return []
    try:
        return translate_batch_to_english(client, model, texts)
    except (ValueError, RuntimeError):
        return [translate_to_english(client, model, t) for t in texts]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fill translated_en on hydrated posts via Ollama."
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Hydrated SQLite (default: common/hydrated_channels.sqlite).",
    )
    p.add_argument(
        "--model",
        type=str,
        default="translategemma:12b",
        help="Ollama model name (default: translategemma:12b).",
    )
    p.add_argument(
        "--ollama-host",
        type=str,
        default="http://127.0.0.1:11434",
        help="Ollama server URL.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip rows that already have non-empty translated_en.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max rows to process (after resume filter).",
    )
    p.add_argument(
        "--commit-every",
        type=int,
        default=10,
        help="SQLite commit interval (default: 10).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Non-English posts per Ollama request (default: 20).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = args.input.expanduser().resolve() if args.input else default_hydrated_db()
    if not path.is_file():
        raise SystemExit(f"Input database not found: {path}")

    try:
        import ollama
    except ImportError as e:
        raise SystemExit(
            "The ollama package is required. Install with: pip install ollama "
            f"({e})"
        ) from e

    client = ollama.Client(host=args.ollama_host)

    con = sqlite3.connect(str(path))
    try:
        master = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='posts'"
        ).fetchone()
        if master is None:
            raise SystemExit(f"No posts table in {path}")

        ensure_translated_en_column(con)

        q = """
            SELECT channel_handle, message_id, text
            FROM posts
            WHERE text IS NOT NULL AND trim(text) <> ''
        """
        if args.resume:
            q += " AND (translated_en IS NULL OR trim(translated_en) = '')"

        q += " ORDER BY channel_handle, message_id"
        rows = con.execute(q).fetchall()

        if args.limit is not None:
            rows = rows[: max(0, args.limit)]

        total = len(rows)
        if total == 0:
            sys.stderr.write("Nothing to translate.\n")
            return

        batch_size = max(1, int(args.batch_size))
        pending = 0
        prefix = "Translating posts: "
        width = len(prefix) + len(str(total)) * 2 + 22
        done = 0

        def bump_commit() -> None:
            nonlocal pending
            pending += 1
            if pending >= max(1, args.commit_every):
                con.commit()
                pending = 0

        need_translate: list[tuple[str, int, str]] = []

        for ch, mid, raw_text in rows:
            s = str(raw_text)
            if is_probably_english(s):
                con.execute(
                    """
                    UPDATE posts SET translated_en = ?
                    WHERE channel_handle = ? AND message_id = ?
                    """,
                    (s, ch, mid),
                )
                bump_commit()
                done += 1
                pct = 100.0 * done / total
                sys.stderr.write(f"\r{prefix}{done}/{total} ({pct:.1f}%)".ljust(width))
                sys.stderr.flush()
            else:
                need_translate.append((ch, mid, s))

        for off in range(0, len(need_translate), batch_size):
            chunk = need_translate[off : off + batch_size]
            texts = [t[2] for t in chunk]
            outs = translate_batch_with_fallback(client, args.model, texts)
            if len(outs) != len(chunk):
                raise RuntimeError(
                    f"batch size mismatch: {len(outs)} translations for {len(chunk)} posts"
                )
            for (ch, mid, _), translated in zip(chunk, outs):
                con.execute(
                    """
                    UPDATE posts SET translated_en = ?
                    WHERE channel_handle = ? AND message_id = ?
                    """,
                    (translated, ch, mid),
                )
                bump_commit()
                done += 1
                pct = 100.0 * done / total
                sys.stderr.write(f"\r{prefix}{done}/{total} ({pct:.1f}%)".ljust(width))
                sys.stderr.flush()

        if pending:
            con.commit()
        sys.stderr.write("\n")
        sys.stderr.flush()
    finally:
        con.close()


if __name__ == "__main__":
    main()
