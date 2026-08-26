#!/usr/bin/env python3
"""
Probe public https://t.me/<handle> URLs built from words and word combinations.

Runs standalone: uses a built-in seed word list (no database required).
Optional: --words-file (one word or pseudo-handle per line), --sqlite to merge
tokens from super_metadataset.sqlite (https://t.me/s/<username> links in posts).

Candidates include single tokens (valid Telegram username shape), pairwise
combinations of seed tokens (w1_w2, w1w2), and—when handle strings are
available—adjacent n-grams as they appear in those strings.

A row is saved only when the HTML includes channel-style markup:
`<div class="tgme_page_extra">…</div>` with text like \"X subscribers\"
(or the singular \"subscriber\"). Output: ``common/discovered_channels.sqlite`` by default.

Run: python3 drivers/discover_channels.py
     python3 drivers/discover_channels.py --max-probes 500 --threads 4
"""
from __future__ import annotations

import argparse
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import Enum
from collections.abc import Iterable
from pathlib import Path
from typing import Mapping

DEFAULT_USER_AGENT = (
    "AntiRIP-ChannelWords/0.1 (+https://github.com/SayakSR/BingeBotRepeat; research)"
)

DEFAULT_MAX_PROBES = 200_000

# --- paths / defaults --------------------------------------------------------


def _repo_root() -> Path:
    """Project root (parent of ``drivers/`` when this file lives there)."""
    return Path(__file__).resolve().parent.parent


def _common_dir() -> Path:
    """Directory for discover/hydrate generated databases and dumps (``<repo>/common``)."""
    return _repo_root() / "common"


def default_sqlite_path() -> Path:
    return _repo_root() / "super_metadataset.sqlite"


# Short tokens still participate in w1_w2 / w1w2 combinations (Telegram usernames are 5–32 chars).
DEFAULT_SEED_WORDS: tuple[str, ...] = (
    "action",
    "anime",
    "binge",
    "bluray",
    "bollywood",
    "boxoffice",
    "channel",
    "cinema",
    "cinephile",
    "comedy",
    "crunchy",
    "documentary",
    "donghua",
    "dorama",
    "download",
    "drama",
    "dubbed",
    "english",
    "episode",
    "fanedit",
    "films",
    "fullhd",
    "hindi",
    "hollywood",
    "horror",
    "korean",
    "mandarin",
    "media",
    "movies",
    "netflix",
    "official",
    "online",
    "original",
    "ott",
    "remux",
    "ripped",
    "series",
    "season",
    "showtime",
    "streaming",
    "studio",
    "subtitle",
    "tamil",
    "telecinema",
    "thriller",
    "tokusatsu",
    "torrent",
    "trailer",
    "truehd",
    "turkish",
    "updates",
    "vietnamese",
    "vip",
    "watch",
    "webdl",
    "webrip",
    "x264",
    "x265",
)


def default_discovered_db() -> Path:
    return _common_dir() / "discovered_channels.sqlite"


def ensure_discovered_channels_schema(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS channels (
            handle TEXT PRIMARY KEY,
            public_url TEXT NOT NULL,
            resolved_url TEXT NOT NULL,
            http_status INTEGER,
            subscribers INTEGER NOT NULL,
            discovered_at_unix REAL NOT NULL
        )
        """
    )
    con.commit()


# --- copied minimal Telegram-web heuristics (see discover.py) ----------------

_EXTRA_DIV_RE = re.compile(
    r'<div\s[^>]*\bclass\s*=\s*["\'][^"\']*\btgme_page_extra\b[^"\']*["\'][^>]*>([^<]*)</div>',
    re.IGNORECASE,
)

# Inner text like "655 282 subscribers" or "1 subscriber"
_SUBSCRIBER_EXTRA_RE = re.compile(
    r"^[\s]*([\d,\s]+)\s+(subscriber|subscribers)[\s]*$",
    re.IGNORECASE,
)


def _subscriber_extra_is_active(inner: str) -> bool:
    return bool(_SUBSCRIBER_EXTRA_RE.match(inner.strip()))


def _parse_subscriber_count_inner(inner: str) -> int | None:
    m = _SUBSCRIBER_EXTRA_RE.match(inner.strip())
    if not m:
        return None
    digits = re.sub(r"\D+", "", m.group(1))
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _page_summary_from_html(html: str, *, max_len: int = 160) -> str:
    if not html or not html.strip():
        return "(empty response)"
    title_match = re.search(
        r"<title[^>]*>([^<]{1,800})</title>",
        html,
        re.IGNORECASE | re.DOTALL,
    )
    if title_match:
        raw = re.sub(r"\s+", " ", title_match.group(1)).strip()
        if raw:
            return raw[:max_len] + ("…" if len(raw) > max_len else "")
    og_match = re.search(
        r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if og_match:
        raw = re.sub(r"\s+", " ", og_match.group(1)).strip()
        if raw:
            return raw[:max_len] + ("…" if len(raw) > max_len else "")
    return "(no title in HTML)"


def _website_says_from_tg_markup(html: str) -> str:
    parts: list[str] = []
    em = _EXTRA_DIV_RE.search(html)
    if em:
        raw = em.group(1).strip()
        parts.append(f"tgme_page_extra: {raw}")
    title_line = _page_summary_from_html(html)
    if title_line not in ("(empty response)", "(no title in HTML)"):
        parts.append(f"title: {title_line}")
    if parts:
        return " | ".join(parts)
    return _page_summary_from_html(html)


def _extract_canonical_url(html: str) -> str | None:
    match = re.search(
        r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    match = re.search(
        r'<meta[^>]+property=["\']og:url["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return None


class PublicProbeStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"


@dataclass(frozen=True)
class PublicProbeResult:
    handle: str
    url: str
    status: PublicProbeStatus
    http_status: int | None
    retry_after_seconds: float | None = None
    detail: str | None = None
    website_says: str | None = None
    subscriber_count: int | None = None


def _classify_public_username_html(body: str) -> PublicProbeStatus:
    """Hit only if tgme_page_extra contains a subscriber count (channel preview)."""
    em = _EXTRA_DIV_RE.search(body)
    if em and _subscriber_extra_is_active(em.group(1)):
        return PublicProbeStatus.VALID
    return PublicProbeStatus.INVALID


def _retry_after_from_headers(headers: Mapping[str, str] | None) -> float | None:
    if not headers:
        return None
    retry = headers.get("Retry-After")
    if not retry:
        return None
    try:
        return float(retry)
    except ValueError:
        return None


def probe_public_handle(
    handle: str,
    *,
    request_timeout_seconds: float = 20.0,
    max_redirects: int = 5,
    user_agent: str = DEFAULT_USER_AGENT,
) -> PublicProbeResult:
    """
    GET https://t.me/<handle> and classify using Telegram web preview markup.
    """
    safe = handle.strip()
    url = f"https://t.me/{safe}"
    headers = {"User-Agent": user_agent, "Accept-Language": "en-US,en;q=0.9"}

    redirect_handler = urllib.request.HTTPRedirectHandler()
    try:
        redirect_handler.max_redirections = max_redirects  # type: ignore[attr-defined]
    except AttributeError:
        pass
    opener = urllib.request.build_opener(redirect_handler)
    req = urllib.request.Request(url, headers=headers, method="GET")

    code: int | None = None
    text: str = ""

    try:
        resp = opener.open(req, timeout=request_timeout_seconds)
        code = int(resp.getcode())
        text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        try:
            text = exc.read().decode("utf-8", errors="replace")
        except Exception:
            text = ""
        if code == 429:
            ra = _retry_after_from_headers(exc.headers)
            says = _website_says_from_tg_markup(text)
            if says in ("(empty response)", "(no title in HTML)"):
                says = "Too Many Requests - slow down"
            return PublicProbeResult(
                handle=safe,
                url=url,
                status=PublicProbeStatus.RATE_LIMITED,
                http_status=code,
                retry_after_seconds=ra,
                detail="HTTP 429",
                website_says=says,
            )
        if code >= 500:
            return PublicProbeResult(
                handle=safe,
                url=url,
                status=PublicProbeStatus.ERROR,
                http_status=code,
                detail=f"server error {code}",
                website_says=_website_says_from_tg_markup(text),
            )
        if code == 404:
            return PublicProbeResult(
                handle=safe,
                url=url,
                status=PublicProbeStatus.INVALID,
                http_status=code,
                website_says=_website_says_from_tg_markup(text),
            )
    except urllib.error.URLError as exc:
        return PublicProbeResult(
            handle=safe,
            url=url,
            status=PublicProbeStatus.ERROR,
            http_status=None,
            detail=str(exc),
            website_says=f"(request failed: {exc})",
        )
    except OSError as exc:
        return PublicProbeResult(
            handle=safe,
            url=url,
            status=PublicProbeStatus.ERROR,
            http_status=None,
            detail=str(exc),
            website_says=f"(request failed: {exc})",
        )

    if code is None:
        return PublicProbeResult(
            handle=safe,
            url=url,
            status=PublicProbeStatus.ERROR,
            http_status=None,
            detail="internal_state_error",
            website_says="(no HTTP status)",
        )

    if code >= 500:
        return PublicProbeResult(
            handle=safe,
            url=url,
            status=PublicProbeStatus.ERROR,
            http_status=code,
            detail=f"server error {code}",
            website_says=_website_says_from_tg_markup(text),
        )

    status = _classify_public_username_html(text)
    final_url = _extract_canonical_url(text) or url
    says = _website_says_from_tg_markup(text)
    subs: int | None = None
    if status is PublicProbeStatus.VALID:
        em = _EXTRA_DIV_RE.search(text)
        if em:
            subs = _parse_subscriber_count_inner(em.group(1))
    return PublicProbeResult(
        handle=safe,
        url=final_url,
        status=status,
        http_status=code,
        detail=None if status is PublicProbeStatus.VALID else "heuristic_invalid",
        website_says=says,
        subscriber_count=subs,
    )


# --- vocabulary + candidates --------------------------------------------------

_HANDLE_RE = re.compile(r"https?://t\.me/s/([^/?#]+)", re.IGNORECASE)
_VALID_USERNAME_RE = re.compile(r"^[a-z](?:[a-z0-9_]{4,31})$")
_TOKEN_FRAGMENT_RE = re.compile(r"^[a-z](?:[a-z0-9_]{0,31})$")


def _is_valid_username_shape(s: str) -> bool:
    return bool(_VALID_USERNAME_RE.match(s))


def _normalize_token_fragment(raw: str) -> str | None:
    s = raw.strip().lower()
    if not s or not _TOKEN_FRAGMENT_RE.fullmatch(s):
        return None
    return s


def load_handles_from_sqlite(path: Path) -> list[str]:
    import sqlite3

    con = sqlite3.connect(path)
    try:
        cur = con.cursor()
        cur.execute("SELECT DISTINCT channel_link FROM posts WHERE channel_link IS NOT NULL")
        out: list[str] = []
        for (link,) in cur.fetchall():
            if not link:
                continue
            m = _HANDLE_RE.search(link)
            if not m:
                continue
            out.append(m.group(1).lower())
        return out
    finally:
        con.close()


def load_words_file(path: Path) -> tuple[set[str], list[str]]:
    """Return (token fragments, pseudo-handle lines) from a text file."""
    tokens: set[str] = set()
    handle_lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        handle_lines.append(low)
        for part in re.split(r"[\s_]+", low):
            frag = _normalize_token_fragment(part)
            if frag:
                tokens.add(frag)
    return tokens, handle_lines


def build_candidates_combined(
    *,
    seed_fragments: Iterable[str],
    handle_strings: Iterable[str],
    include_singles: bool = True,
    include_bigrams: bool = True,
    include_trigrams: bool = True,
    include_concat_pairs: bool = True,
    cross_trigram_sample_limit: int = 0,
    rng: random.Random | None = None,
) -> list[str]:
    """
    Build candidate usernames: singles, pairwise combos across the fragment set,
    adjacent n-grams from handle_strings (split on '_'), and optionally a random
    sample of ordered triples from distinct fragments.
    """
    rnd = rng or random.Random()
    words: set[str] = set()
    for x in seed_fragments:
        frag = _normalize_token_fragment(x)
        if frag:
            words.add(frag)

    adj_bigrams: set[str] = set()
    adj_trigrams: set[str] = set()
    adj_concats: set[str] = set()

    for h in handle_strings:
        parts = [p for p in h.lower().split("_") if p]
        for p in parts:
            frag = _normalize_token_fragment(p)
            if frag:
                words.add(frag)
        for i in range(len(parts) - 1):
            adj_bigrams.add(f"{parts[i]}_{parts[i + 1]}")
            adj_concats.add(f"{parts[i]}{parts[i + 1]}")
        for i in range(len(parts) - 2):
            adj_trigrams.add(f"{parts[i]}_{parts[i + 1]}_{parts[i + 2]}")

    flat = sorted(words)
    cross_bigrams: set[str] = set()
    cross_concats: set[str] = set()
    for i, a in enumerate(flat):
        for j, b in enumerate(flat):
            if i == j:
                continue
            cross_bigrams.add(f"{a}_{b}")
            cross_concats.add(f"{a}{b}")

    cross_trigrams: set[str] = set()
    if (
        include_trigrams
        and cross_trigram_sample_limit > 0
        and len(flat) >= 3
    ):
        seen: set[tuple[str, str, str]] = set()
        max_tries = max(50_000, cross_trigram_sample_limit * 200)
        tries = 0
        while len(cross_trigrams) < cross_trigram_sample_limit and tries < max_tries:
            tries += 1
            a, b, c = rnd.sample(flat, 3)
            key = (a, b, c)
            if key in seen:
                continue
            seen.add(key)
            cross_trigrams.add(f"{a}_{b}_{c}")

    cands: set[str] = set()
    if include_singles:
        for w in words:
            if _is_valid_username_shape(w):
                cands.add(w)
    if include_bigrams:
        for b in adj_bigrams | cross_bigrams:
            if _is_valid_username_shape(b):
                cands.add(b)
    if include_trigrams:
        for t in adj_trigrams | cross_trigrams:
            if _is_valid_username_shape(t):
                cands.add(t)
    if include_concat_pairs:
        for c in adj_concats | cross_concats:
            if _is_valid_username_shape(c):
                cands.add(c)
    return sorted(cands)


@dataclass
class WordHitRecord:
    handle: str
    public_url: str
    resolved_url: str
    http_status: int | None
    subscribers: int
    discovered_at_unix: float


class WordChannelRunner:
    def __init__(
        self,
        *,
        min_delay_seconds: float = 0.0,
        request_timeout_seconds: float = 20.0,
        user_agent: str = DEFAULT_USER_AGENT,
        output_db: Path | str | None = None,
    ) -> None:
        self.min_delay_seconds = min_delay_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.user_agent = user_agent
        self.output_db = Path(output_db) if output_db else None

    def run(
        self,
        handles_to_try: list[str],
        *,
        workers: int = 1,
    ) -> list[WordHitRecord]:
        workers = max(1, workers)
        hits: list[WordHitRecord] = []
        sink_con: sqlite3.Connection | None = None
        if self.output_db is not None:
            self.output_db.parent.mkdir(parents=True, exist_ok=True)
            sink_con = sqlite3.connect(str(self.output_db), check_same_thread=False)
            ensure_discovered_channels_schema(sink_con)

        queue = list(handles_to_try)
        idx_lock = threading.Lock()
        stats_lock = threading.Lock()
        print_lock = threading.Lock()
        io_lock = threading.Lock()
        stats = {"found": 0, "done": 0}

        def worker() -> None:
            backoff = self.min_delay_seconds
            while True:
                with idx_lock:
                    if not queue:
                        break
                    handle = queue.pop(0)
                probe_url = f"https://t.me/{handle}"
                with print_lock:
                    print(f"Probing {probe_url}", flush=True)
                result = probe_public_handle(
                    handle,
                    request_timeout_seconds=self.request_timeout_seconds,
                    user_agent=self.user_agent,
                )
                with stats_lock:
                    stats["done"] += 1
                    if result.status is PublicProbeStatus.VALID:
                        stats["found"] += 1
                        subs = result.subscriber_count
                        sub_note = f"{subs:,} subscribers" if subs is not None else "? subscribers"
                        detail = f"  active ({sub_note}) — {result.url}"
                    elif result.status is PublicProbeStatus.RATE_LIMITED:
                        detail = "  rate limited, backing off…"
                    elif result.status is PublicProbeStatus.ERROR:
                        detail = f"  error ({result.detail})"
                    else:
                        detail = "  not active"
                    stat_line = f"Stats: {stats['found']} found / {stats['done']}"
                with print_lock:
                    print(detail, flush=True)
                    print(stat_line, flush=True)
                if result.status is PublicProbeStatus.VALID:
                    subs = result.subscriber_count
                    if subs is None:
                        subs = 0
                    record = WordHitRecord(
                        handle=result.handle,
                        public_url=f"https://t.me/{result.handle}",
                        resolved_url=result.url,
                        http_status=result.http_status,
                        subscribers=subs,
                        discovered_at_unix=time.time(),
                    )
                    with io_lock:
                        hits.append(record)
                        if sink_con is not None:
                            sink_con.execute(
                                """
                                INSERT OR REPLACE INTO channels (
                                    handle, public_url, resolved_url,
                                    http_status, subscribers, discovered_at_unix
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    record.handle,
                                    record.public_url,
                                    record.resolved_url,
                                    record.http_status,
                                    record.subscribers,
                                    record.discovered_at_unix,
                                ),
                            )
                            sink_con.commit()
                if result.status is PublicProbeStatus.RATE_LIMITED:
                    sleep_s = result.retry_after_seconds or backoff
                    time.sleep(max(sleep_s, self.min_delay_seconds))
                    backoff = min(backoff * 1.5, 60.0)
                else:
                    backoff = self.min_delay_seconds
                    time.sleep(self.min_delay_seconds)

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(worker) for _ in range(workers)]
                wait(futures)
                for f in futures:
                    exc = f.exception()
                    if exc is not None:
                        raise exc
        finally:
            if sink_con is not None:
                sink_con.close()
        return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Probe https://t.me/<handle> URLs from words / combinations "
            "(built-in seed list; optional --words-file / --sqlite)."
        ),
    )
    parser.add_argument(
        "--max-probes",
        type=int,
        default=DEFAULT_MAX_PROBES,
        help=(
            f"Maximum number of candidate handles to try (default: {DEFAULT_MAX_PROBES:_}). "
            "Increase or decrease with caution (rate limits, runtime)."
        ),
    )
    parser.add_argument(
        "--sqlite",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional: merge handles from channel_link rows (t.me/s/...) in this SQLite DB.",
    )
    parser.add_argument(
        "--words-file",
        action="append",
        type=Path,
        default=[],
        metavar="PATH",
        help="Optional text file (one token or pseudo-handle per line; # comments). Repeatable.",
    )
    parser.add_argument(
        "--output-db",
        type=Path,
        default=None,
        help=(
            "SQLite database path (append replaces rows by handle). "
            "Default: common/discovered_channels.sqlite next to this script"
        ),
    )
    parser.add_argument(
        "--min-delay",
        type=float,
        default=0.0,
        help="Seconds to wait between probes in each worker (default: 0).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Number of parallel worker threads (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for shuffling (and cross-trigram sampling).",
    )
    parser.add_argument(
        "--cross-trigram-samples",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Draw N random w1_w2_w3 candidates from distinct seed fragments (default: 0). "
            "Ignored if --no-trigrams."
        ),
    )
    parser.add_argument(
        "--no-singles",
        action="store_true",
        help="Disable single-token candidates.",
    )
    parser.add_argument(
        "--no-bigrams",
        action="store_true",
        help="Disable bigrams (adjacent from handles + cross-word pairs).",
    )
    parser.add_argument(
        "--no-trigrams",
        action="store_true",
        help="Disable trigrams (adjacent from handles + cross-trigram samples).",
    )
    parser.add_argument(
        "--no-concat-pairs",
        action="store_true",
        help="Disable pairwise concatenations (adjacent + cross).",
    )
    args = parser.parse_args(argv)

    output_db = args.output_db if args.output_db is not None else default_discovered_db()

    seeds: set[str] = set()
    for w in DEFAULT_SEED_WORDS:
        frag = _normalize_token_fragment(w)
        if frag:
            seeds.add(frag)

    handle_strings: list[str] = []
    for wf in args.words_file:
        if not wf.is_file():
            raise SystemExit(f"Words file not found: {wf}")
        file_tokens, file_handles = load_words_file(wf)
        seeds |= file_tokens
        handle_strings.extend(file_handles)

    sqlite_note = ""
    if args.sqlite is not None:
        if not args.sqlite.is_file():
            raise SystemExit(f"SQLite database not found: {args.sqlite}")
        sqlite_handles = load_handles_from_sqlite(args.sqlite)
        handle_strings.extend(sqlite_handles)
        sqlite_note = f"{len(sqlite_handles)} DB handles merged; "

    rng = random.Random(args.seed if args.seed is not None else time.time_ns() % (2**32))

    candidates = build_candidates_combined(
        seed_fragments=seeds,
        handle_strings=handle_strings,
        include_singles=not args.no_singles,
        include_bigrams=not args.no_bigrams,
        include_trigrams=not args.no_trigrams,
        include_concat_pairs=not args.no_concat_pairs,
        cross_trigram_sample_limit=args.cross_trigram_samples,
        rng=rng,
    )

    rng.shuffle(candidates)
    to_attempt = candidates[: max(0, args.max_probes)]

    print(
        f"Vocabulary: {len(seeds)} seed fragment(s); {sqlite_note}"
        f"{len(handle_strings)} handle line(s); "
        f"{len(candidates)} plausible username candidate(s); trying {len(to_attempt)}.",
        flush=True,
    )

    runner = WordChannelRunner(
        min_delay_seconds=args.min_delay,
        output_db=output_db,
    )
    hits = runner.run(to_attempt, workers=args.threads)
    print(
        f"Done. Saved {len(hits)} channel(s) to {output_db.resolve()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
