#!/usr/bin/env python3
"""
Match Telegram post text against TMDB titles using a **small local LLM (Ollama)** +
Aho–Corasick.

Pipeline: batched **Ollama** calls (default 20 posts) ask for titles per post; each
title must **literally appear** in that post (after normalization) before TMDB matching,
which blocks hallucinated defaults like unrelated famous shows.

Requires: ``pip install -r requirements.txt``, Ollama running locally, and the model
pulled (e.g. ``ollama pull gemma3:1b``).

Adds ``tmdb_extractions_json`` to ``posts``.

  python3 drivers/extraction.py
  python3 drivers/extraction.py --ollama-model gemma3:1b --resume --limit 100
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent

_WS_RE = re.compile(r"\s+")
_HYPHEN_UNDERSCORE_RUN = re.compile(r"[_\-\u2013\u2014]+")
_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")
_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")

# Normalized full titles that are common English tokens / ultra-generic film names.
_GENERIC_EXACT_TITLES: frozenset[str] = frozenset(
    """
    it her him us up off out age air all any arm art ash ask ate bad bag bar bat bay
    bed bee bet big bit box boy bud bus but buy can cap car cat cop cow cry cup cut
    dad dam day dew did die dig dog dot dry due dye ear eat egg ego end era eve eye
    fad fan far fat fed fee few fin fir fit fly fog fox fry fun gap gas gel gem get
    gin god got gum gun gym guy had ham hat hay hem hen hid hip his hit hob hog hop
    hot how hub hug hum hut ice icy ill ink inn ion ire jam jar jet job joy jug key
    kid kit lab lad lag lap law lay led leg let lid lie lip lit log lot low mad man
    map mat men met mid mix mob mom mop mud mug mum nap net new nod nor not nun nut
    oak oar odd off oil old one orb ore our out own pad pan paw pay pea pen pet pie
    pig pin pit pod pop pot pro pug pun pup rag ram rap rat raw ray red rib rid rim
    rip rob rod rot row rub rug rum run rut sad sag sap sat saw say sea set sew she
    shy sin sip sir sis sit six ski sky sly sob sod son sow soy spy sty sub sue sum
    sun tag tan tap tar tax tea ten thy tic tie tin tip toe tom too top tot toy try
    tub tug van vet vie war was wax way web wed wee wet who why wig win wit wok won
    woo yay yes yet you zip zoo able acid acre aids aka aide alas ally also alto
    amen amid arab arch area army atom auto away baby back bake bald ball band
    bank bare barn base bath beam bean bear beat beck beer bell belt bend best bike
    bill bind biol bird bite blow blue blur boat body bold bolt bomb bond bone book
    boom boot bore born boss both bowl bulk burn bush busy cafe cage cake call calm
    came camp card care case cash cast cave cell chat chef chip city club coal coat
    code coin cold come cook cool cope copy cord core cost crew crop crow cube cult
    cure curl cute dark data date dawn deal dear debt deck deep den denver dial
    dice died diet dirt disc dish disk dive dock does done door dose down drag draw
    drip drop drug drum duck duke dull dust duty each earn ease east echo edge edit
    else epic even ever evil exam face fact fade fail fair fake fall fame farm fast
    fate fear feed feel fell felt file fill film find fine fire firm fish five flag
    flat flaw flee flip flow foam foil fold folk font food foot ford form fort
    foul four free frog from fuel full fund gain game gang gate gave gear gene gift
    girl give glad goal goat goes gold golf gone good gore grab gray grew grey
    grit grow gulf hail hair half hall hand hang hard harm hate haul head heal
    heap hear heat held hell help here hero hide high hill hire hold hole holy home
    hood hook hope horn hose host hour huge hung hunt hurt hymn icon idea inch
    info into iron item java john join joke jump junk jury just keen keep kent
    kept keys kick kill kind king knee knew knot know lace lack lady laid lake
    lamb lame land lane last late lawn lead leaf leak lean leap left lend lens
    less liar life lift like limb line link lion list live load loan lock logo
    long look loop lord lose loss lost loud love luck lush made maid mail main make
    male mall many mark mars mart mask mass mast mate math meal mean meat meet mega
    melt menu mere mess mile milk mill mind mine mini miss mode mold monk moon
    more moss most move much myth nail name navy near neck need neon news next nice
    nick nine node none noon norm nose note noun okay once only onto open oral
    org ounce page paid pain pair pale palm park part pass past path peak pear peel
    pert pick pile pine pink pipe plan play plug poem poet poke pole poll polo
    pond pony pool poor pope pork port pose post pray prep prey prime print prior
    prom prop pub pull pure push quit race rack raid rail rain rake rank rare rate
    read real redo reed reef reel rely rent rest rice rich ride ring riot rise risk
    road rock rode role roll roof room root rope rose rush rust safe said sake sale
    salt same sand save scan scar seal seat seed seek seem self sell send sent
    sesh ship shoe shop shot show shut sick side sign silk silt sing sink site
    size skin skip slab slam slip slow snap snow soak soap soil sold solo some
    song soon sort soul soup sour span spin spit star stay stem step stir stop
    such suit surf swan swim sync tact tail take tale talk tall tank tape task
    taxi team tech tell tent term test text than that them then they thin this
    thou tide tile till time tint tiny tire tone took tool tops tore torn tour town
    tree trek trig trio trip true tube tuck tuna tune turn twin ugly undo unit
    upon used user vain vale vast vat vein very vice view visa void volt vote wage
    wait wake walk wall wand want warm warn wash wave weak wear week well west
    what when whim whip whom wide wife wild wind wine wing wire wise wish wolf
    wood word wore work wrap yard yarn yawn year yoga york your zero zone
    """.split()
)

# Telegram / spam / meta vocabulary: never treat as TMDB work titles (single token
# or use in phrase / combination rules below).
_FORBIDDEN_WORK_SINGLE: frozenset[str] = frozenset(
    """
    channel channels chanel
    sale sales sell selling sold
    credit debit card cards
    loan loans mortgage banking bank banks
    offer offers promo promos promotion discount
    admin administrator moderators moderator mod mods owner
    subscribe subscription subscriptions follower followers following
    backup backups verified officialfan official unmute ban bans join joining
    chat chats dm inbox group groups link links forwarded forward forwards
    click apply applying application payment pay invoice receipts
    bitcoin crypto wallet investment invest referrals referral
    members member subscribers subscriber update updates alert alerts
    notification notifications spam report reports block blocked
    buy purchase cart order checkout refund plz please dmme
    """.split()
)

# Normalized multi-token phrases that must not be indexed or emitted.
_FORBIDDEN_WORK_BIGRAMS: frozenset[str] = frozenset(
    """
    credit card debit card gift card charge card bank card store card
    for sale on sale up for sale channel sale
    contact us dm me reach out
    """.split()
)

# If every token in a title is one of these (plus optional "the"/"a"/"an"/"for"), drop.
_STOP_TOKENS_WEAK: frozenset[str] = frozenset(
    """
    the a an for to of and or in on at with from by as is
    """.split()
)


def _normalized_tokens(norm: str) -> list[str]:
    return [x for x in norm.split() if x]


def _is_blocked_non_work_title(norm: str) -> bool:
    """
    Block commerce/meta/phrasing that should never be treated as a movie or TV title
    for this pipeline (e.g. \"Channel\", \"credit card\", \"Channel for Sale\").
    """
    if not norm:
        return True
    if norm in _FORBIDDEN_WORK_BIGRAMS:
        return True
    toks = _normalized_tokens(norm)
    if not toks:
        return True
    if len(toks) == 1:
        return toks[0] in _FORBIDDEN_WORK_SINGLE
    # Any adjacent pair forms a forbidden bigram (covers "credit card", "for sale").
    for i in range(len(toks) - 1):
        if f"{toks[i]} {toks[i + 1]}" in _FORBIDDEN_WORK_BIGRAMS:
            return True
    # Entire title is only weak words + commerce tokens (e.g. "channel for sale").
    substantive = [t for t in toks if t not in _STOP_TOKENS_WEAK]
    if substantive and all(t in _FORBIDDEN_WORK_SINGLE for t in substantive):
        return True
    return False


def _normalize_title(s: str) -> str:
    t = unicodedata.normalize("NFKC", s).strip().lower()
    t = _HYPHEN_UNDERSCORE_RUN.sub(" ", t)
    t = _WS_RE.sub(" ", t)
    return t.strip()


@dataclass(frozen=True)
class TmdbRow:
    media_type: str
    tmdb_id: str
    original_title: str
    release_year: str | None
    production_companies: str | None
    production_countries: str | None

    def as_json_obj(self) -> dict[str, str | None]:
        return {
            "media_type": self.media_type,
            "tmdb_id": self.tmdb_id,
            "original_title": self.original_title,
            "release_year": self.release_year,
            "production_companies": self.production_companies,
            "production_countries": self.production_countries,
        }


def _should_index_needle(norm: str) -> bool:
    if len(norm) < 4:
        return False
    if not norm:
        return False
    if _is_blocked_non_work_title(norm):
        return False
    if norm in _GENERIC_EXACT_TITLES:
        return False
    if norm.isdigit():
        return len(norm) >= 4
    if " " not in norm and len(norm) < 5:
        return False
    return True


def _boundary_ok(haystack: str, start: int, end: int) -> bool:
    if start > 0:
        c = haystack[start - 1]
        if c.isalnum() or c in "_'":
            return False
    if end + 1 < len(haystack):
        c = haystack[end + 1]
        if c.isalnum() or c in "_'":
            return False
    return True


def _select_non_overlapping(
    raw: list[tuple[int, int, tuple[TmdbRow, ...]]],
) -> list[tuple[int, int, tuple[TmdbRow, ...]]]:
    raw.sort(key=lambda x: (x[1] - x[0] + 1, -x[0]), reverse=True)
    out: list[tuple[int, int, tuple[TmdbRow, ...]]] = []
    used: list[tuple[int, int]] = []
    for start, end, rows in raw:
        ok = True
        for a, b in used:
            if not (end < a or start > b):
                ok = False
                break
        if ok:
            out.append((start, end, rows))
            used.append((start, end))
    out.sort(key=lambda x: x[0])
    return out


def _build_automaton(
    tmdb_path: Path,
) -> object:
    import ahocorasick  # noqa: PLC0415

    needle_payloads: dict[str, list[TmdbRow]] = {}

    con = sqlite3.connect(str(tmdb_path))
    try:
        for row in con.execute(
            """
            SELECT id, original_title, release_year, production_companies,
                   production_countries, title
            FROM movies
            WHERE COALESCE(trim(original_title), '') != ''
               OR COALESCE(trim(title), '') != ''
            """
        ):
            tid, otitle, year, companies, countries, title = row
            label = (otitle or title or "").strip()
            if not label:
                continue
            norm = _normalize_title(label)
            if not _should_index_needle(norm):
                continue
            tr = TmdbRow(
                "movie",
                str(tid),
                str(otitle or title or ""),
                str(year) if year is not None else None,
                str(companies) if companies is not None else None,
                str(countries) if countries is not None else None,
            )
            needle_payloads.setdefault(norm, []).append(tr)

        for row in con.execute(
            """
            SELECT id, original_name, release_year, production_companies,
                   origin_countries, name
            FROM tv_shows
            WHERE COALESCE(trim(original_name), '') != ''
               OR COALESCE(trim(name), '') != ''
            """
        ):
            tid, oname, year, companies, origin, name = row
            label = (oname or name or "").strip()
            if not label:
                continue
            norm = _normalize_title(label)
            if not _should_index_needle(norm):
                continue
            tr = TmdbRow(
                "tv",
                str(tid),
                str(oname or name or ""),
                str(year) if year is not None else None,
                str(companies) if companies is not None else None,
                str(origin) if origin is not None else None,
            )
            needle_payloads.setdefault(norm, []).append(tr)
    finally:
        con.close()

    needle_map: dict[str, tuple[TmdbRow, ...]] = {}
    for k, lst in needle_payloads.items():
        seen: set[tuple[str, str]] = set()
        uniq: list[TmdbRow] = []
        for r in lst:
            key = (r.media_type, r.tmdb_id)
            if key not in seen:
                seen.add(key)
                uniq.append(r)
        if uniq:
            needle_map[k] = tuple(uniq)

    A = ahocorasick.Automaton()
    for needle, payload in needle_map.items():
        A.add_word(needle, (needle, payload))
    A.make_automaton()
    return A


def _match_tmdb_in_span(
    automaton: object,
    norm_span: str,
) -> list[tuple[int, int, tuple[TmdbRow, ...]]]:
    raw: list[tuple[int, int, tuple[TmdbRow, ...]]] = []
    for end_idx, bundle in automaton.iter(norm_span):  # type: ignore[union-attr]
        needle, payload_rows = bundle
        nlen = len(needle)
        start_idx = end_idx - nlen + 1
        if start_idx < 0:
            continue
        if norm_span[start_idx : end_idx + 1] != needle:
            continue
        if not _boundary_ok(norm_span, start_idx, end_idx):
            continue
        raw.append((start_idx, end_idx, payload_rows))
    return _select_non_overlapping(raw)


def _strip_json_fence(raw: str) -> str:
    t = raw.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I)
    t = re.sub(r"\s*```\s*$", "", t)
    return t


def _parse_llm_json_array(raw: str) -> list[str]:
    t = _strip_json_fence(raw)
    if not t:
        return []
    m = _JSON_ARRAY_RE.search(t)
    if not m:
        return []
    try:
        val = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(val, list):
        return []
    out: list[str] = []
    for x in val:
        if isinstance(x, str):
            s = x.strip()
            if s:
                out.append(s)
    return out


def _parse_llm_batch_titles(raw: str, n: int) -> dict[int, list[str]]:
    """Expect {\"0\": [...], \"1\": [...], ...} with string keys."""
    t = _strip_json_fence(raw)
    if not t:
        return {}
    m = _JSON_OBJECT_RE.search(t)
    if not m:
        return {}
    try:
        val = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(val, dict):
        return {}
    norm_entries: dict[str, object] = {}
    for k, v in val.items():
        if isinstance(k, int):
            norm_entries[str(k)] = v
        elif isinstance(k, str) and k.strip().isdigit():
            norm_entries[k.strip()] = v
    out: dict[int, list[str]] = {}
    for i in range(n):
        key = str(i)
        if key not in norm_entries:
            continue
        arr = norm_entries[key]
        if not isinstance(arr, list):
            continue
        titles: list[str] = []
        for x in arr:
            if isinstance(x, str) and x.strip():
                titles.append(x.strip())
        out[i] = titles
    return out


def _phrase_evidence_in_post(phrase: str, norm_post: str) -> bool:
    """
    ``phrase`` and ``norm_post`` must already be NFKC/lowercased/spacing-normalized.
    Multi-word phrases: require contiguous substring.
    Single-word: require a token-like occurrence (not a substring of a longer token).
    """
    if not phrase or phrase not in norm_post:
        return False
    if " " in phrase:
        return True
    for m in re.finditer(re.escape(phrase), norm_post):
        s, e = m.span()
        left_ok = s == 0 or not norm_post[s - 1].isalnum()
        right_ok = e == len(norm_post) or not norm_post[e].isalnum()
        if left_ok and right_ok:
            return True
    return False


def _titles_evidence_backed(candidates: list[str], norm_post: str) -> list[str]:
    """
    Drop LLM hallucinations: keep a title only if it is supported by the post text
    (whole-word rules for single tokens; phrase substring for multi-word titles).
    """
    if not norm_post.strip() or not candidates:
        return []
    kept: list[str] = []
    seen_norm: set[str] = set()
    for cand in candidates:
        nc = _normalize_title(cand)
        if len(nc) < 2:
            continue
        if _is_blocked_non_work_title(nc):
            continue
        if nc in seen_norm:
            continue
        if not _phrase_evidence_in_post(nc, norm_post):
            continue
        seen_norm.add(nc)
        kept.append(cand.strip())
    return kept


def _llm_list_titles_single(
    client: object,
    model: str,
    body: str,
    max_chars: int,
    max_tokens: int,
) -> list[str]:
    snippet = body if len(body) <= max_chars else body[:max_chars] + "\n…"
    prompt = (
        "Read the single message below.\n"
        "List ONLY movie or TV series titles whose words literally appear in the "
        "message (or are an obvious exact reference to that title in context).\n"
        "Rules: Do not guess. Do not invent titles. If there are none, output []. "
        "Ignore bank/finance spam, URLs, and product ads unless a real show/film "
        "title is clearly named in the text.\n"
        "Output ONLY a JSON array of strings. No markdown. No keys. No explanation.\n\n"
        f"Message:\n{snippet}"
    )
    resp = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0, "num_predict": max_tokens},
    )
    msg = resp.get("message") or {}
    content = str(msg.get("content") or "").strip()
    return _parse_llm_json_array(content)


def _llm_batch_titles(
    client: object,
    model: str,
    bodies: list[str],
    max_chars_per_post: int,
    max_tokens: int,
) -> dict[int, list[str]]:
    n = len(bodies)
    if n == 0:
        return {}
    blocks: list[str] = []
    for i, body in enumerate(bodies):
        snippet = body if len(body) <= max_chars_per_post else (
            body[:max_chars_per_post] + "\n…"
        )
        blocks.append(f"Post {i}:\n{snippet}")
    joined = "\n\n---\n\n".join(blocks)
    prompt = (
        f"You will read {n} numbered posts: Post 0 … Post {n - 1}.\n"
        "For each post, output ONLY movie or TV series titles whose words literally "
        "appear in that post's text (or an obvious exact title reference there).\n"
        "Rules:\n"
        "- If a post has no such title, use [] for that index.\n"
        "- Do not guess. Do not invent titles. Do not copy unrelated examples.\n"
        "- Ignore pure spam (loans, credit cards, random URLs) with no show/film name.\n"
        "Output ONLY one JSON object whose keys are the strings \"0\" through "
        f'"{n - 1}" and values are JSON arrays of strings. No markdown.\n\n'
        f"{joined}"
    )
    resp = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0, "num_predict": max_tokens},
    )
    msg = resp.get("message") or {}
    content = str(msg.get("content") or "").strip()
    return _parse_llm_batch_titles(content, n)


def _tmdb_from_candidates(
    automaton: object,
    candidates: list[str],
) -> list[dict[str, str | None]]:
    seen_keys: set[tuple[str, str]] = set()
    out_objs: list[dict[str, str | None]] = []
    for cand in candidates:
        norm_span = _normalize_title(cand)
        if len(norm_span) < 2:
            continue
        if _is_blocked_non_work_title(norm_span):
            continue
        for _s, _e, rows in _match_tmdb_in_span(automaton, norm_span):
            for r in rows:
                tnorm = _normalize_title(r.original_title)
                if _is_blocked_non_work_title(tnorm):
                    continue
                k = (r.media_type, r.tmdb_id)
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                out_objs.append(r.as_json_obj())
    return out_objs


def _post_body(translated_en: object, text: object) -> str:
    te = translated_en if translated_en is not None else ""
    s = str(te).strip()
    if s:
        return unicodedata.normalize("NFKC", s)
    t = text if text is not None else ""
    return unicodedata.normalize("NFKC", str(t))


def ensure_extractions_column(con: sqlite3.Connection) -> None:
    cur = con.execute("PRAGMA table_info(posts)")
    names = {str(r[1]) for r in cur.fetchall()}
    if "tmdb_extractions_json" not in names:
        con.execute("ALTER TABLE posts ADD COLUMN tmdb_extractions_json TEXT")
        con.commit()


def _posts_column_names(con: sqlite3.Connection) -> frozenset[str]:
    cur = con.execute("PRAGMA table_info(posts)")
    return frozenset(str(r[1]) for r in cur.fetchall())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TMDB extraction via Ollama LLM + TMDB index.")
    p.add_argument(
        "--hydrated",
        type=Path,
        default=_REPO_ROOT / "common" / "hydrated_channels.sqlite",
    )
    p.add_argument(
        "--tmdb",
        type=Path,
        default=_REPO_ROOT
        / "common"
        / "content_reference_list"
        / "tmdb.sqlite",
    )
    p.add_argument(
        "--ollama-host",
        type=str,
        default="http://127.0.0.1:11434",
    )
    p.add_argument(
        "--ollama-model",
        type=str,
        default="gemma3:1b",
        help="Ollama model tag (default: gemma3:1b).",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=2000,
        help="Max characters of each post's text in the LLM prompt (default: 2000).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=384,
        help="LLM max_tokens for a single-post fallback call (default: 384).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Posts per Ollama request (default: 20).",
    )
    p.add_argument(
        "--batch-max-tokens",
        type=int,
        default=3072,
        help="LLM max_tokens for batched JSON output (default: 3072).",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--commit-every", type=int, default=200)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hydrated_path = args.hydrated.expanduser().resolve()
    tmdb_path = args.tmdb.expanduser().resolve()

    if not hydrated_path.is_file():
        raise SystemExit(f"Missing hydrated DB: {hydrated_path}")
    if not tmdb_path.is_file():
        raise SystemExit(f"Missing TMDB DB: {tmdb_path}")

    try:
        import ollama  # noqa: PLC0415
    except ImportError as e:
        raise SystemExit(
            "Install ollama: pip install ollama "
            f"({e})"
        ) from e

    client = ollama.Client(host=args.ollama_host)

    try:
        automaton = _build_automaton(tmdb_path)
    except ImportError as e:
        raise SystemExit(
            "Install pyahocorasick: pip install pyahocorasick "
            f"({e})"
        ) from e

    sys.stderr.write(
        f"Ollama model={args.ollama_model!r} host={args.ollama_host}; "
        "scanning posts…\n"
    )

    con = sqlite3.connect(str(hydrated_path))
    try:
        ensure_extractions_column(con)
        cols = _posts_column_names(con)
        has_te = "translated_en" in cols
        if has_te:
            q = """
            SELECT channel_handle, message_id, translated_en, text
            FROM posts
            WHERE COALESCE(nullif(trim(translated_en), ''), nullif(trim(text), ''))
                  IS NOT NULL
            """
        else:
            q = """
            SELECT channel_handle, message_id, NULL AS translated_en, text
            FROM posts
            WHERE nullif(trim(text), '') IS NOT NULL
            """
        if args.resume:
            q += (
                " AND (tmdb_extractions_json IS NULL OR "
                "trim(tmdb_extractions_json) = '' OR tmdb_extractions_json = '[]')"
            )
        q += " ORDER BY channel_handle, message_id"
        rows = con.execute(q).fetchall()
        if args.limit is not None:
            rows = rows[: max(0, args.limit)]

        total = len(rows)
        pending = 0
        prefix = "tmdb extraction: "
        width = len(prefix) + len(str(max(total, 1))) * 2 + 24

        batch_size = max(1, args.batch_size)
        done = 0
        batch_max_tok = max(256, args.batch_max_tokens)

        row_idx = 0
        while row_idx < len(rows):
            chunk = rows[row_idx : row_idx + batch_size]
            bodies = [_post_body(r[2], r[3]) for r in chunk]
            n = len(chunk)

            parsed = _llm_batch_titles(
                client,
                args.ollama_model,
                bodies,
                max(256, args.max_chars),
                batch_max_tok,
            )
            if len(parsed) < n or any(i not in parsed for i in range(n)):
                parsed = {}
                for i, body in enumerate(bodies):
                    parsed[i] = _llm_list_titles_single(
                        client,
                        args.ollama_model,
                        body,
                        max(256, args.max_chars),
                        max(32, args.max_tokens),
                    )

            for i, (ch, mid, translated_en, text) in enumerate(chunk):
                body = bodies[i]
                norm_post = _normalize_title(body)
                raw_list = list(parsed.get(i, []))
                candidates = _titles_evidence_backed(raw_list, norm_post)
                matches = _tmdb_from_candidates(automaton, candidates)
                blob = json.dumps(matches, ensure_ascii=False) if matches else "[]"
                con.execute(
                    """
                    UPDATE posts SET tmdb_extractions_json = ?
                    WHERE channel_handle = ? AND message_id = ?
                    """,
                    (blob, ch, mid),
                )
                done += 1
                pending += 1
                if pending >= max(1, args.commit_every):
                    con.commit()
                    pending = 0
                pct = 100.0 * done / total if total else 100.0
                sys.stderr.write(f"\r{prefix}{done}/{total} ({pct:.1f}%)".ljust(width))
                sys.stderr.flush()

            row_idx += batch_size

        if pending:
            con.commit()
        sys.stderr.write("\n")
    finally:
        con.close()


if __name__ == "__main__":
    main()
