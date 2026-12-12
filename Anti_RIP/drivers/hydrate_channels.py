#!/usr/bin/env python3
"""
Fetch recent messages from channels listed in ``common/discovered_channels.sqlite`` (by
default) via Telegram MTProto (Telethon) and store them in
``common/hydrated_channels.sqlite``.

The `posts.text` column uses the message caption when present; if it is empty
and the post has a document with DocumentAttributeFilename, `text` is set to
those file names (multiple names joined with newlines).

The `posts.reactions` column stores JSON arrays derived from Telegram
MessageReactions (ReactionCount + ReactionEmoji), e.g.
[{ "emoticon": "❤", "count": 7 }, …]. Custom emoji reactions use
`custom_emoji_document_id`.

`posts.depth` is the crawl distance: discovered seed channels are 0; public
`t.me/username` handles found in post text extend the crawl (+1 each hop, up to
``--max-depth``). Each referenced channel yields up to ``--limit`` posts.

``posts.shared_by`` is ``original`` at depth 0; at deeper hops it holds the
``https://t.me/<referrer>`` link for the channel whose posts contained the
discovery link (first referrer wins per channel when deduplicated).

``posts.channel_link`` is the public channel URL for the post's channel:
``https://t.me/<channel_handle>``.

Requires: pip install -r requirements.txt

Credentials: copy config.example.json to ``drivers/config.json`` and set api_id, api_hash,
phone (E.164). First run may prompt for the login code Telegram sends.
Optional key password (string) for 2FA; session_name (string) for the ``.session`` file under ``drivers/``.

Run:
  python3 drivers/hydrate_channels.py
  python3 drivers/hydrate_channels.py --discovered common/discovered_channels.sqlite \\
      --output common/hydrated_channels.sqlite --limit 10

Per-message raw JSON dumps default to ``common/channel_jsons/<channel_handle>/…``
relative to the repository root unless ``--channel-json-root`` is set.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import sqlite3
import time
from collections import deque
from datetime import date, datetime, timezone
from pathlib import Path

# Telegram public usernames — used to filter junk under t.me/.
_HANDLE_RE = re.compile(r"^[a-z](?:[a-z0-9_]{4,31})$", re.I)
_TME_RESERVED = frozenset(
    (
        "+",
        "s",
        "joinchat",
        "addstickers",
        "addemoji",
        "proxy",
        "iv",
        "login",
        "setlanguage",
        "share",
        "msg",
        "addlist",
        "folder",
        "contact",
        "invoice",
        "giftcode",
    )
)


def extract_t_me_public_handles(text: str) -> set[str]:
    """Public @handles mentioned via t.me/ or telegram.me/ links (excluding +invites etc.)."""
    out: set[str] = set()
    if not text or not text.strip():
        return out
    for m in re.finditer(
        r"(?:https?://)?(?:t\.me|telegram\.me)/([^\s?#<>\"']+)",
        text,
        flags=re.IGNORECASE,
    ):
        path = (m.group(1) or "").strip().strip("/")
        if not path or path.startswith("+"):
            continue
        parts = [p for p in path.split("/") if p]
        if not parts:
            continue
        if parts[0].lower() == "c" and len(parts) >= 2 and parts[1].isdigit():
            continue
        candidate: str
        if parts[0].lower() == "s" and len(parts) >= 2:
            candidate = parts[1]
        else:
            candidate = parts[0]
        if candidate.startswith("+") or not candidate.strip():
            continue
        cand = candidate.lower().strip("@")
        if cand in _TME_RESERVED:
            continue
        if cand.isdigit():
            continue
        if _HANDLE_RE.fullmatch(cand):
            out.add(cand)
    return out


def _repo_root() -> Path:
    """Project root (parent of ``drivers/`` when this file lives there)."""
    return Path(__file__).resolve().parent.parent


def _drivers_dir() -> Path:
    """Directory containing hydrate_channels.py and default ``config.json``."""
    return Path(__file__).resolve().parent


def _common_dir() -> Path:
    """Directory for discover/hydrate generated databases and dumps (``<repo>/common``)."""
    return _repo_root() / "common"


def default_config_path() -> Path:
    return _drivers_dir() / "config.json"


def default_discovered_db() -> Path:
    return _common_dir() / "discovered_channels.sqlite"


def default_hydrated_db() -> Path:
    return _common_dir() / "hydrated_channels.sqlite"


def default_channel_json_root() -> Path:
    return _common_dir() / "channel_jsons"


def _sanitize_for_json(obj: object) -> object:
    """Make Telethon to_dict()-style structures JSON-safe (bytes → base64 meta)."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        return {
            "_type": "bytes_base64",
            "data": base64.b64encode(raw).decode("ascii"),
        }
    if isinstance(obj, datetime):
        if obj.tzinfo is None:
            obj = obj.replace(tzinfo=timezone.utc)
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(x) for x in obj]
    if hasattr(obj, "to_dict"):
        return _sanitize_for_json(obj.to_dict())
    return str(obj)


def write_message_raw_json(dest: Path, msg: object) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(msg, "to_dict"):
        payload: object = msg.to_dict()
    else:
        payload = {
            "_": "Unavailable",
            "id": getattr(msg, "id", None),
            "note": "message object had no to_dict(); partial dump only",
        }
    safe = _sanitize_for_json(payload)
    dest.write_text(
        json.dumps(safe, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
# Depth-0 seeds: no referring channel stored in SQLite.
SHARED_BY_ORIGINAL = "original"


_POSTS_CREATE_SQL = """
CREATE TABLE posts (
    depth INTEGER NOT NULL,
    shared_by TEXT NOT NULL,
    channel_link TEXT NOT NULL,
    channel_handle TEXT NOT NULL,
    message_id INTEGER NOT NULL,
    date_unix REAL,
    text TEXT,
    views INTEGER,
    forwards INTEGER,
    reactions TEXT,
    has_media INTEGER NOT NULL DEFAULT 0,
    post_link TEXT NOT NULL,
    fetched_at_unix REAL NOT NULL,
    PRIMARY KEY (channel_handle, message_id)
)
"""


_POSTS_COLUMNS_REQUIRED = frozenset(
    {
        "depth",
        "shared_by",
        "channel_handle",
        "message_id",
        "post_link",
        "fetched_at_unix",
    }
)


def _posts_schema_need_rebuild(col_names: list[str]) -> bool:
    """Rebuild only when the table is unreadable — not after ALTER-added columns."""
    if not col_names:
        return True
    names_set = frozenset(col_names)
    if not _POSTS_COLUMNS_REQUIRED.issubset(names_set):
        return True

    canon = ["depth", "shared_by", "channel_link", "channel_handle", "message_id"]
    legacy = ["depth", "shared_by", "channel_handle", "message_id"]
    if (
        len(col_names) >= len(canon)
        and col_names[: len(canon)] == canon
    ):
        return False
    if (
        len(col_names) >= len(legacy)
        and col_names[: len(legacy)] == legacy
    ):
        return False
    return True


def ensure_hydrated_schema(con: sqlite3.Connection) -> None:
    master = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='posts'"
    ).fetchone()
    if master is None:
        con.execute(_POSTS_CREATE_SQL)
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_posts_channel ON posts(channel_handle)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_posts_depth ON posts(depth)"
        )
        con.commit()
        return

    col_info = con.execute("PRAGMA table_info(posts)").fetchall()
    col_names = [row[1] for row in col_info]
    needs_rebuild = not col_names or _posts_schema_need_rebuild(col_names)

    if needs_rebuild:
        con.execute("ALTER TABLE posts RENAME TO posts_old")
        con.execute(_POSTS_CREATE_SQL)
        old_names = [row[1] for row in con.execute("PRAGMA table_info(posts_old)").fetchall()]
        rows = con.execute("SELECT * FROM posts_old").fetchall()
        for row in rows:
            od = dict(zip(old_names, row))
            depth_val = int(od.get("depth", 0))
            if od.get("shared_by") is not None and od.get("shared_by") != "":
                sb = str(od["shared_by"])
            elif depth_val == 0:
                sb = SHARED_BY_ORIGINAL
            else:
                sb = "unknown"
            ch_raw = str(od.get("channel_handle") or "")
            ch_link_raw = od.get("channel_link")
            if isinstance(ch_link_raw, str) and ch_link_raw.strip():
                cl = ch_link_raw.strip()
            elif ch_raw:
                cl = channel_public_tme_link(ch_raw)
            else:
                cl = ""
            con.execute(
                """
                INSERT OR REPLACE INTO posts (
                    depth, shared_by, channel_link, channel_handle, message_id, date_unix, text,
                    views, forwards, reactions, has_media, post_link,
                    fetched_at_unix
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    depth_val,
                    sb,
                    cl,
                    od["channel_handle"],
                    int(od["message_id"]),
                    od.get("date_unix"),
                    od.get("text"),
                    od.get("views"),
                    od.get("forwards"),
                    od.get("reactions"),
                    int(od.get("has_media") or 0),
                    od["post_link"],
                    od["fetched_at_unix"],
                ),
            )
        con.execute("DROP TABLE posts_old")
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_posts_channel ON posts(channel_handle)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_posts_depth ON posts(depth)"
        )
        con.commit()
        return

    cols = set(col_names)
    if "reactions" not in cols:
        con.execute("ALTER TABLE posts ADD COLUMN reactions TEXT")
    if "channel_link" not in cols:
        con.execute("ALTER TABLE posts ADD COLUMN channel_link TEXT")
        con.execute(
            """
            UPDATE posts
            SET channel_link = 'https://t.me/'
                || ltrim(lower(trim(channel_handle)), '@')
            WHERE channel_link IS NULL OR channel_link = ''
            """
        )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_posts_channel ON posts(channel_handle)"
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_posts_depth ON posts(depth)"
    )
    con.commit()


def load_telegram_config(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(
            f"Missing {path}. Copy config.example.json to drivers/config.json "
            "and fill in credentials."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("api_id", "api_hash", "phone")
    missing = [k for k in required if data.get(k) in (None, "")]
    if missing:
        raise SystemExit(
            f"config.json missing or empty required keys: {', '.join(sorted(set(missing)))}"
        )
    api_id_raw = data["api_id"]
    if isinstance(api_id_raw, str):
        try:
            api_id_val = int(api_id_raw)
        except ValueError:
            raise SystemExit("config.json: api_id must be an integer.") from None
    elif isinstance(api_id_raw, int):
        api_id_val = api_id_raw
    else:
        raise SystemExit("config.json: api_id must be an integer.")
    if api_id_val <= 0:
        raise SystemExit("config.json: api_id must be a positive integer.")
    data["api_id"] = api_id_val
    if not isinstance(data["api_hash"], str) or len(data["api_hash"]) < 8:
        raise SystemExit("config.json: api_hash must be a non-empty string.")
    if not isinstance(data["phone"], str):
        raise SystemExit("config.json: phone must be a string (e.g. +15551234567).")
    data.setdefault("session_name", "antirrip")
    if not isinstance(data["session_name"], str):
        raise SystemExit("config.json: session_name must be a string.")
    pwd = data.get("password")
    if pwd is not None and not isinstance(pwd, str):
        raise SystemExit("config.json: password must be a string or null.")
    return data


def load_channel_handles(discovered_path: Path) -> list[str]:
    if not discovered_path.is_file():
        raise SystemExit(f"Discovered database not found: {discovered_path}")
    con = sqlite3.connect(discovered_path)
    try:
        cur = con.execute(
            "SELECT handle FROM channels ORDER BY discovered_at_unix DESC"
        )
        handles = [row[0] for row in cur.fetchall()]
        if not handles:
            raise SystemExit(
                f"No rows in channels table: {discovered_path} "
                "(run discover_channels.py first)."
            )
        return handles
    finally:
        con.close()


def post_link_for(handle: str, message_id: int) -> str:
    return f"https://t.me/{handle}/{message_id}"


def channel_public_tme_link(handle: str) -> str:
    """Stable public URL for @handle (channels / public chats)."""
    return f"https://t.me/{handle.strip().lower().lstrip('@')}"


def _effective_post_text_for_sqlite(msg: object) -> str:
    """
    Prefer message caption. If empty, use DocumentAttributeFilename.file_name when present
    on the Telegram document attachment (matches raw JSON `_` DocumentAttributeFilename).
    """
    from telethon.tl.types import DocumentAttributeFilename

    text = getattr(msg, "message", None) or ""
    text = text.strip()
    if text:
        return text

    document = getattr(msg, "document", None)
    if document is None:
        media = getattr(msg, "media", None)
        if media is not None:
            document = getattr(media, "document", None)
    if document is None:
        return ""

    filenames: list[str] = []
    seen: set[str] = set()
    for attr in getattr(document, "attributes", None) or []:
        if isinstance(attr, DocumentAttributeFilename):
            fn = getattr(attr, "file_name", None)
            if fn:
                fn = str(fn)
                if fn not in seen:
                    seen.add(fn)
                    filenames.append(fn)

    if not filenames:
        return ""
    return "\n".join(filenames) if len(filenames) > 1 else filenames[0]


def _reactions_json_for_sqlite(msg: object) -> str | None:
    """
    Serialize MessageReactions.results to JSON matching TL structure where possible:
    [{"emoticon": "❤", "count": 7}, ...] for ReactionEmoji, or custom_emoji_document_id otherwise.
    """
    from telethon.tl.types import ReactionCustomEmoji, ReactionEmoji

    reacts = getattr(msg, "reactions", None)
    if not reacts:
        return None
    results = getattr(reacts, "results", None) or []
    if not results:
        return None

    out: list[dict[str, int | str]] = []
    for rc in results:
        count_raw = getattr(rc, "count", None)
        count = int(count_raw) if count_raw is not None else 0
        reaction = getattr(rc, "reaction", None)
        if reaction is None:
            continue
        if isinstance(reaction, ReactionEmoji):
            em = getattr(reaction, "emoticon", None)
            if em is not None:
                out.append({"emoticon": str(em), "count": count})
        elif isinstance(reaction, ReactionCustomEmoji):
            did = getattr(reaction, "document_id", None)
            if did is not None:
                out.append({"custom_emoji_document_id": int(did), "count": count})
        else:
            out.append({"reaction": type(reaction).__name__, "count": count})

    if not out:
        return None
    return json.dumps(out, ensure_ascii=False)


async def hydrate_channels_async(
    *,
    config: dict,
    seed_handles: list[str],
    sql_con: sqlite3.Connection,
    channel_json_root: Path,
    limit: int,
    max_depth: int,
) -> tuple[int, int]:
    """BFS hydrate channels by ``depth``; returns (posts_rows, fetch_failures)."""
    from telethon import TelegramClient
    from telethon.errors import ChannelPrivateError, RPCError
    from telethon.errors import UsernameInvalidError
    from telethon.errors import UsernameNotOccupiedError
    from telethon.tl.types import MessageEmpty, MessageService

    session = _drivers_dir() / f"{config['session_name']}.session"
    client = TelegramClient(
        str(session),
        config["api_id"],
        config["api_hash"],
    )
    password_kw: dict[str, str] = {}
    if config.get("password"):
        password_kw["password"] = config["password"]

    inserted_total = 0
    channel_errors = 0
    now = time.time()

    queue: deque[tuple[str, int, str]] = deque()
    for raw in seed_handles:
        hn = raw.strip().lower().lstrip("@")
        if _HANDLE_RE.fullmatch(hn):
            queue.append((hn, 0, SHARED_BY_ORIGINAL))
        else:
            print(f"[skip invalid seed handle] {raw!r}", flush=True)

    visited: set[str] = set()

    await client.start(phone=config["phone"], **password_kw)
    try:
        while queue:
            handle, depth, shared_by = queue.popleft()
            if handle in visited:
                continue
            if depth > max_depth:
                continue

            try:
                entity = await client.get_entity(handle)
            except (
                RPCError,
                ChannelPrivateError,
                UsernameInvalidError,
                UsernameNotOccupiedError,
                ValueError,
                TypeError,
            ) as exc:
                print(f"[skip] @{handle} depth={depth}: {exc}", flush=True)
                channel_errors += 1
                continue

            visited.add(handle)

            link_targets: set[str] = set()
            stored = 0
            fetch_cap = min(max(limit * 20, limit), 500)
            async for msg in client.iter_messages(entity, limit=fetch_cap):
                if stored >= limit:
                    break
                if isinstance(msg, (MessageEmpty, MessageService)):
                    continue
                dt = getattr(msg, "date", None)
                date_unix = float(dt.timestamp()) if dt is not None else None
                body = _effective_post_text_for_sqlite(msg)
                link_targets.update(extract_t_me_public_handles(body))

                views_val = getattr(msg, "views", None)
                fw = getattr(msg, "forwards", None)
                reactions_json = _reactions_json_for_sqlite(msg)
                has_media = 1 if (getattr(msg, "media", None) is not None) else 0
                link = post_link_for(handle, msg.id)
                channel_link = channel_public_tme_link(handle)
                sql_con.execute(
                    """
                    INSERT OR REPLACE INTO posts (
                        depth, shared_by, channel_link, channel_handle, message_id, date_unix, text,
                        views, forwards, reactions, has_media,
                        post_link, fetched_at_unix
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        depth,
                        shared_by,
                        channel_link,
                        handle,
                        int(msg.id),
                        date_unix,
                        body,
                        views_val,
                        fw,
                        reactions_json,
                        has_media,
                        link,
                        now,
                    ),
                )
                json_path = channel_json_root / handle / f"{int(msg.id)}.json"
                try:
                    write_message_raw_json(json_path, msg)
                except Exception as exc:
                    print(
                        f"[warn] @{handle}/{msg.id}.json write failed: {exc}",
                        flush=True,
                    )
                stored += 1

            queued_here = 0
            referrer = channel_public_tme_link(handle)
            if depth < max_depth:
                for lh in sorted(link_targets):
                    if lh == handle:
                        continue
                    queue.append((lh, depth + 1, referrer))
                    queued_here += 1

            sql_con.commit()
            inserted_total += stored
            print(
                f"@{handle} depth={depth}: stored {stored} post(s); "
                f"queued {queued_here} t.me handle link(s)",
                flush=True,
            )
    finally:
        await client.disconnect()

    return inserted_total, channel_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hydrate Telegram channel posts into SQLite using Telethon.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.json (default: drivers/config.json beside this script).",
    )
    parser.add_argument(
        "--discovered",
        type=Path,
        default=None,
        help="discovered_channels.sqlite path (default: common/discovered_channels.sqlite).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output SQLite path (default: common/hydrated_channels.sqlite).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Latest N channel messages per channel fetch (default: 10).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        metavar="D",
        help=(
            "Include posts from channels up to crawl distance D "
            "(seeds discovered_channels = 0, t.me links in text +1 each hop). Default: 2."
        ),
    )
    parser.add_argument(
        "--channel-json-root",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Base directory for raw message JSON dumps: "
            "DIR/<channel_handle>/<message_id>.json "
            "(default: common/channel_jsons under the repository root)."
        ),
    )
    args = parser.parse_args(argv)

    cfg_path = args.config if args.config is not None else default_config_path()
    discovered_path = (
        args.discovered if args.discovered is not None else default_discovered_db()
    )
    output_path = args.output if args.output is not None else default_hydrated_db()
    limit = max(1, args.limit)
    max_depth = max(0, args.max_depth)
    channel_json_root = (
        args.channel_json_root
        if args.channel_json_root is not None
        else default_channel_json_root()
    )

    config = load_telegram_config(cfg_path)
    handles = load_channel_handles(discovered_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sql_con = sqlite3.connect(output_path)
    ensure_hydrated_schema(sql_con)

    try:
        inserted, errs = asyncio.run(
            hydrate_channels_async(
                config=config,
                seed_handles=handles,
                sql_con=sql_con,
                channel_json_root=channel_json_root,
                limit=limit,
                max_depth=max_depth,
            )
        )
    finally:
        sql_con.close()

    print(
        f"Done. {inserted} post row(s) in {output_path.resolve()} "
        f"({errs} channel(s) skipped due to errors). "
        f"Raw JSON under {channel_json_root.resolve()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
