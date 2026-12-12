#!/usr/bin/env python3
"""
Build ``tmdb.sqlite`` using the TMDB HTTP API v3 (no bundled TMDB SQLite dump).

Schemas match ``drivers/extraction.py`` and legacy ``build_tmdb.py``: tables ``movies``
and ``tv_shows``. Rows are sourced from TMDB pagination + detail endpoints — see README
in this folder and https://developer.themoviedb.org/docs/getting-started .

Authentication: ``--api-key`` or ``TMDB_API_KEY`` env var.

  export TMDB_API_KEY="your_v3_read_token"
  python3 build_tmdb_from_api.py --max-movie-pages 200 --max-tv-pages 200

This script is cautious about rate limits (small pause between requests; honors 429).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_TMDB_ROOT = "https://api.themoviedb.org/3"

# Same DDL as ``build_tmdb.py`` — keep in sync so ``extraction.py`` picks up columns unchanged.
_MOVIES_SCHEMA = """
CREATE TABLE movies (
    id TEXT,
    title TEXT,
    original_title TEXT,
    release_date TEXT,
    popularity TEXT,
    vote_average TEXT,
    vote_count TEXT,
    overview TEXT,
    release_year TEXT,
    production_companies TEXT,
    genres TEXT,
    production_countries TEXT,
    spoken_languages TEXT,
    budget TEXT,
    revenue TEXT,
    runtime TEXT,
    status TEXT,
    homepage TEXT,
    tagline TEXT
);
"""

_TV_SCHEMA = """
CREATE TABLE tv_shows (
    id TEXT,
    name TEXT,
    original_name TEXT,
    first_air_date TEXT,
    popularity TEXT,
    vote_average TEXT,
    vote_count TEXT,
    overview TEXT,
    release_year TEXT,
    production_companies TEXT,
    genres TEXT,
    origin_countries TEXT,
    languages TEXT,
    spoken_languages TEXT,
    number_of_seasons TEXT,
    number_of_episodes TEXT,
    status TEXT,
    homepage TEXT,
    tagline TEXT
);
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build tmdb.sqlite from TMDB API v3 (discover → detail rows).",
    )
    p.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="TMDB API v3 key (fallback: TMDB_API_KEY env).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=_SCRIPT_DIR / "tmdb.sqlite",
        help=f"Output path (default: {_SCRIPT_DIR / 'tmdb.sqlite'}).",
    )
    p.add_argument(
        "--max-movie-pages",
        type=int,
        default=200,
        help="Discover/movie pages to fetch (~20 IDs per page, default 200).",
    )
    p.add_argument(
        "--max-tv-pages",
        type=int,
        default=200,
        help="Discover/tv pages to fetch (~20 IDs per page, default 200).",
    )
    p.add_argument(
        "--movie-sort",
        type=str,
        default="vote_count.desc",
        help='TMDB ``sort_by`` for discover movie (default: vote_count.desc).',
    )
    p.add_argument(
        "--tv-sort",
        type=str,
        default="vote_count.desc",
        help='TMDB ``sort_by`` for discover TV (default: vote_count.desc).',
    )
    p.add_argument(
        "--min-votes",
        type=int,
        default=40,
        help="Filter discover results with vote_count >= this many (default: 40).",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.06,
        help="Seconds to sleep between each HTTP request (default: 0.06).",
    )
    return p.parse_args()


def _api_key(cli_key: str | None) -> str:
    raw = (
        cli_key.strip()
        if cli_key and str(cli_key).strip()
        else ""
    )
    env = os.environ.get("TMDB_API_KEY") or ""
    key = raw or env.strip()
    if not key:
        raise SystemExit(
            "Provide a TMDB API key: --api-key … or TMDB_API_KEY environment variable.\n"
            "See https://developer.themoviedb.org/docs/getting-started"
        )
    return key


def _api_get(
    api_key: str,
    path: str,
    query: dict[str, str],
    *,
    sleep_s: float,
) -> dict[str, Any]:
    q = dict(query)
    q["api_key"] = api_key
    qs = urllib.parse.urlencode(q)
    full = f"{_TMDB_ROOT}/{path.lstrip('/')}?{qs}"

    def _curl() -> bytes:
        req = urllib.request.Request(
            full,
            headers={
                "Accept": "application/json",
                "User-Agent": "AntiRIP-tmdb-sync/1.0 (research/education)",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    while True:
        time.sleep(max(0.0, sleep_s))
        try:
            raw = _curl()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                retry = e.headers.get("Retry-After")
                wait = float(retry) if retry and retry.isdigit() else 2.5
                sys.stderr.write(f"HTTP 429; sleeping {wait}s …\n")
                time.sleep(wait)
                continue
            msg = e.read().decode(errors="replace") if hasattr(e, "read") else ""
            raise SystemExit(f"HTTP {e.code} for {full}\n{msg}") from e
        except urllib.error.URLError as e:
            raise SystemExit(f"Network error fetching {full}: {e}") from e
        text = raw.decode("utf-8")
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise SystemExit(f"Invalid JSON from {full}: {e}") from e


def _comma_spoken(items: Any) -> str | None:
    if not isinstance(items, list) or not items:
        return None
    out: list[str] = []
    for x in items:
        if isinstance(x, dict):
            nm = (
                x.get("english_name")
                or x.get("name")
                or x.get("iso_639_1")
                or ""
            )
            if isinstance(nm, str) and nm.strip():
                out.append(nm.strip())
    return ",".join(out) if out else None


def _comma_names(items: Any, key: str = "name") -> str | None:
    if not isinstance(items, list) or not items:
        return None
    out: list[str] = []
    for x in items:
        if isinstance(x, dict):
            nm = x.get(key)
            if isinstance(nm, str) and nm.strip():
                out.append(nm.strip())
    return ",".join(out) if out else None


def _year_from_iso_date(d: Any) -> str | None:
    if not isinstance(d, str) or len(d) < 4:
        return None
    y = d[:4]
    return y if y.isdigit() else None


def _movie_row(api_key: str, *, sleep_s: float, mid: int) -> tuple[Any, ...]:
    detail = _api_get(api_key, f"movie/{int(mid)}", {}, sleep_s=sleep_s)
    pcs = detail.get("production_companies") or []
    pct = detail.get("production_countries") or []
    genres = detail.get("genres") or []
    spoken = detail.get("spoken_languages") or []
    return (
        str(detail.get("id") if detail.get("id") is not None else mid),
        detail.get("title"),
        detail.get("original_title"),
        detail.get("release_date"),
        str(detail.get("popularity") if detail.get("popularity") is not None else ""),
        str(detail.get("vote_average") if detail.get("vote_average") is not None else ""),
        str(detail.get("vote_count") if detail.get("vote_count") is not None else ""),
        detail.get("overview"),
        _year_from_iso_date(detail.get("release_date")),
        _comma_names(pcs),
        _comma_names(genres),
        _comma_names(pct, key="name"),
        _comma_spoken(spoken),
        str(detail.get("budget") if detail.get("budget") is not None else ""),
        str(detail.get("revenue") if detail.get("revenue") is not None else ""),
        str(detail.get("runtime") if detail.get("runtime") is not None else ""),
        detail.get("status"),
        detail.get("homepage"),
        detail.get("tagline"),
    )


def _tv_row(api_key: str, *, sleep_s: float, tid: int) -> tuple[Any, ...]:
    detail = _api_get(api_key, f"tv/{int(tid)}", {}, sleep_s=sleep_s)
    pcs = detail.get("production_companies") or []
    genres = detail.get("genres") or []
    origin = detail.get("origin_country") or []
    langs = detail.get("languages") or []
    spoken = detail.get("spoken_languages") or []
    if isinstance(origin, list) and all(isinstance(x, str) for x in origin):
        oc_str = ",".join(x.upper() for x in origin if x.strip()) or None
    else:
        oc_str = None
    lang_str = (
        ",".join(
            str(x.get("english_name") or x.get("name") or "").strip()
            for x in langs
            if isinstance(x, dict)
        ).strip()
        or None
    )
    spoken_str = (
        ",".join(
            str(x.get("english_name") or x.get("name") or "").strip()
            for x in spoken
            if isinstance(x, dict)
        ).strip()
        or None
    )
    return (
        str(detail.get("id") if detail.get("id") is not None else tid),
        detail.get("name"),
        detail.get("original_name"),
        detail.get("first_air_date"),
        str(detail.get("popularity") if detail.get("popularity") is not None else ""),
        str(detail.get("vote_average") if detail.get("vote_average") is not None else ""),
        str(detail.get("vote_count") if detail.get("vote_count") is not None else ""),
        detail.get("overview"),
        _year_from_iso_date(detail.get("first_air_date")),
        _comma_names(pcs),
        _comma_names(genres),
        oc_str,
        lang_str,
        spoken_str,
        str(detail.get("number_of_seasons") if detail.get("number_of_seasons") is not None else ""),
        str(detail.get("number_of_episodes") if detail.get("number_of_episodes") is not None else ""),
        detail.get("status"),
        detail.get("homepage"),
        detail.get("tagline"),
    )


def _discover_ids(
    api_key: str,
    *,
    path: str,
    sort_by: str,
    min_votes: int,
    max_pages: int,
    sleep_s: float,
) -> list[int]:
    ids_seen: list[int] = []
    seen: set[int] = set()
    for page in range(1, max(1, max_pages) + 1):
        data = _api_get(
            api_key,
            path,
            {
                "sort_by": sort_by,
                "vote_count.gte": str(max(1, min_votes)),
                "page": str(page),
            },
            sleep_s=sleep_s,
        )
        results = data.get("results")
        if not isinstance(results, list) or not results:
            break
        for item in results:
            if not isinstance(item, dict):
                continue
            rid = item.get("id")
            if isinstance(rid, bool):
                continue
            try:
                mid = int(rid)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if mid not in seen:
                seen.add(mid)
                ids_seen.append(mid)
        total_pages = data.get("total_pages")
        if isinstance(total_pages, int) and page >= total_pages:
            break
    return ids_seen


def main() -> None:
    args = parse_args()
    api_key = _api_key(args.api_key)
    out_path = args.out.expanduser().resolve()

    mv_pages = max(0, args.max_movie_pages)
    tv_pages = max(0, args.max_tv_pages)
    sleep_s = max(0.0, args.sleep)

    sys.stderr.write(
        "Fetching discover lists (movies + TV); then resolving each detail…\n"
    )
    movie_ids = _discover_ids(
        api_key,
        path="discover/movie",
        sort_by=args.movie_sort,
        min_votes=args.min_votes,
        max_pages=mv_pages,
        sleep_s=sleep_s,
    ) if mv_pages else []
    tv_ids = _discover_ids(
        api_key,
        path="discover/tv",
        sort_by=args.tv_sort,
        min_votes=args.min_votes,
        max_pages=tv_pages,
        sleep_s=sleep_s,
    ) if tv_pages else []

    if out_path.exists():
        out_path.unlink()

    dst = sqlite3.connect(str(out_path))
    try:
        dst.executescript(_MOVIES_SCHEMA + _TV_SCHEMA)
        dst.commit()

        _q19 = "(" + ",".join(["?"] * 19) + ")"
        nm = 0
        for mid in movie_ids:
            dst.execute(
                f"INSERT INTO movies VALUES {_q19}",
                _movie_row(api_key, sleep_s=sleep_s, mid=mid),
            )
            nm += 1
            if nm % 200 == 0:
                dst.commit()
                sys.stderr.write(f"movies inserted: {nm} …\n")

        nt = 0
        for tid in tv_ids:
            dst.execute(
                f"INSERT INTO tv_shows VALUES {_q19}",
                _tv_row(api_key, sleep_s=sleep_s, tid=tid),
            )
            nt += 1
            if nt % 200 == 0:
                dst.commit()
                sys.stderr.write(f"tv_shows inserted: {nt} …\n")

        dst.commit()
        sys.stderr.write(
            f"Done → {out_path}\nmovies: {nm} row(s); tv_shows: {nt} row(s)\n"
        )
    finally:
        dst.close()


if __name__ == "__main__":
    main()
