#!/usr/bin/env python3
"""
Build per–production-company SQLite reports from ``common/hydrated_channels.sqlite``.

Posts are grouped by production company: every post with TMDB data that
matches a company in ``common/report_contacts.json`` is placed in that
company's report (one post → one report; e.g. ten Netflix posts → one
``Netflix_<timestamp>.sqlite`` with ten rows in ``entries``).

Recipient name and email come from the same contacts file.

Each report is a SQLite file under ``common/reports/`` named
``<production_company_slug>_<YYYYMMDD_HHMMSS>.sqlite`` with:

- ``report_meta`` — production company, generation time, send_to fields
- ``entries`` — one row per post (hydrated columns except ``depth`` and
  ``predicted_json``; ``predicted_json`` becomes comma-separated
  ``intent_labels`` from ``label_1``–``label_3``; ``report_to`` holds the
  recipient email; ``report_sent`` defaults to ``false``; plus ``infringed_title``,
  ``release_year``, ``production_companies``, ``production_countries``)

  python3 drivers/create_report.py
  python3 drivers/create_report.py --input common/hydrated_channels.sqlite
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent

_FILENAME_SLUG_RE = re.compile(r"[^\w\-.]+")

_ENTRY_JSON_COLUMNS = frozenset(
    {
        "reactions",
        "tmdb_extractions_json",
    }
)

_ENTRY_EXCLUDE_COLUMNS = frozenset({"depth"})

_TMDB_ENTRY_COLUMNS = (
    "infringed_title",
    "release_year",
    "production_companies",
    "production_countries",
)

# Not a TMDB production company — contact only (e.g. platform abuse desk).
_GROUPING_EXCLUDE = frozenset({"telegram abuse"})


def _common_dir() -> Path:
    return _REPO_ROOT / "common"


def default_hydrated_db() -> Path:
    return _common_dir() / "hydrated_channels.sqlite"


def default_contacts_path() -> Path:
    return _common_dir() / "report_contacts.json"


def default_reports_dir() -> Path:
    return _common_dir() / "reports"


def _filename_slug(name: str) -> str:
    slug = _FILENAME_SLUG_RE.sub("_", name.strip())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "unknown"


def _normalize_key(name: str) -> str:
    return name.strip().casefold()


def load_contacts(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    """
    Return (reportable company names in file order, case-folded name → contact).

    ``Telegram Abuse`` is kept in contacts for send_to lookup but excluded from
    report grouping.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON array of contacts")
    reportable_order: list[str] = []
    out: dict[str, dict[str, str]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        email = str(item.get("email") or "").strip()
        if not name:
            continue
        out[_normalize_key(name)] = {"name": name, "email": email}
        if _normalize_key(name) not in _GROUPING_EXCLUDE:
            reportable_order.append(name)
    return reportable_order, out


def _canonical_contact_company(
    tmdb_company: str,
    contacts: dict[str, dict[str, str]],
) -> str | None:
    contact = contacts.get(_normalize_key(tmdb_company))
    return contact["name"] if contact else None


def _primary_company_for_post(
    tmdb_companies: set[str],
    reportable_order: list[str],
    contacts: dict[str, dict[str, str]],
) -> str | None:
    """Pick one report bucket when a post matches several known companies."""
    matched: set[str] = set()
    for raw in tmdb_companies:
        canonical = _canonical_contact_company(raw, contacts)
        if canonical:
            matched.add(canonical)
    for name in reportable_order:
        if name in matched:
            return name
    return None


def _companies_from_tmdb_item(item: object) -> list[str]:
    if not isinstance(item, dict):
        return []
    raw = item.get("production_companies")
    if raw is None:
        return []
    return [c.strip() for c in str(raw).split(";") if c.strip()]


def _parse_json_column(value: object) -> object | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _post_row_dict(
    col_names: list[str],
    row: tuple[object, ...],
) -> dict[str, object | None]:
    d: dict[str, object | None] = {}
    for name, val in zip(col_names, row, strict=True):
        if name in ("predicted_json", "tmdb_extractions_json", "reactions"):
            d[name] = _parse_json_column(val)
        else:
            d[name] = val
    return d


def _tmdb_items_for_company(
    tmdb_blob: object | None,
    company: str,
) -> list[dict[str, object]]:
    if not isinstance(tmdb_blob, list):
        return []
    company_key = _normalize_key(company)
    matched: list[dict[str, object]] = []
    for item in tmdb_blob:
        if not isinstance(item, dict):
            continue
        companies = {_normalize_key(c) for c in _companies_from_tmdb_item(item)}
        if company_key in companies:
            matched.append(item)
    return matched


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _intent_labels_from_predicted(predicted: object) -> str | None:
    """Comma-separated ``label_1``, ``label_2``, ``label_3`` (non-empty only)."""
    if not isinstance(predicted, dict):
        return None
    parts: list[str] = []
    for key in ("label_1", "label_2", "label_3"):
        val = predicted.get(key)
        if val is not None and str(val).strip():
            parts.append(str(val).strip())
    if not parts:
        return None
    return ",".join(parts)


def _report_entry_columns(col_names: list[str]) -> list[str]:
    out: list[str] = []
    for name in col_names:
        if name in _ENTRY_EXCLUDE_COLUMNS:
            continue
        if name == "predicted_json":
            out.append("intent_labels")
            continue
        out.append(name)
    if "predicted_json" not in col_names:
        out.append("intent_labels")
    return out + list(_TMDB_ENTRY_COLUMNS) + ["report_to", "report_sent"]


def _build_report_entry(
    post: dict[str, object | None],
    company: str,
    tmdb: list[object],
) -> dict[str, object | None]:
    entry = {
        k: v
        for k, v in post.items()
        if k not in _ENTRY_EXCLUDE_COLUMNS and k != "predicted_json"
    }
    entry["intent_labels"] = _intent_labels_from_predicted(post.get("predicted_json"))
    entry.update(_infringement_fields_from_tmdb(tmdb, company))
    return entry


def _infringement_fields_from_tmdb(
    tmdb_blob: object | None,
    company: str,
) -> dict[str, str | None]:
    """Map the first TMDB match for ``company`` to report entry columns."""
    empty = dict.fromkeys(_TMDB_ENTRY_COLUMNS, None)
    matched = _tmdb_items_for_company(tmdb_blob, company)
    if not matched:
        return empty
    item = matched[0]
    return {
        "infringed_title": _optional_str(item.get("original_title")),
        "release_year": _optional_str(item.get("release_year")),
        "production_companies": _optional_str(item.get("production_companies")),
        "production_countries": _optional_str(item.get("production_countries")),
    }


def _posts_column_names(con: sqlite3.Connection) -> list[str]:
    cur = con.execute("PRAGMA table_info(posts)")
    return [str(r[1]) for r in cur.fetchall()]


def group_posts_by_company(
    con: sqlite3.Connection,
    reportable_order: list[str],
    contacts: dict[str, dict[str, str]],
) -> tuple[list[str], dict[str, list[dict[str, object]]]]:
    col_names = _posts_column_names(con)
    if not col_names:
        raise SystemExit("No posts table in database.")

    rows = con.execute(
        f"SELECT {', '.join(col_names)} FROM posts ORDER BY channel_handle, message_id"
    ).fetchall()

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    assigned_posts: set[tuple[str, int]] = set()

    for row in rows:
        post = _post_row_dict(col_names, row)
        tmdb = post.get("tmdb_extractions_json")
        if not isinstance(tmdb, list) or not tmdb:
            continue

        tmdb_companies: set[str] = set()
        for item in tmdb:
            for company in _companies_from_tmdb_item(item):
                tmdb_companies.add(company)

        company = _primary_company_for_post(tmdb_companies, reportable_order, contacts)
        if company is None:
            continue

        ch = str(post.get("channel_handle") or "")
        mid = int(post.get("message_id") or 0)
        key = (ch, mid)
        if key in assigned_posts:
            continue
        assigned_posts.add(key)

        grouped[company].append(_build_report_entry(post, company, tmdb))

    entry_columns = _report_entry_columns(col_names)
    return entry_columns, grouped


def _sql_type_for_column(name: str) -> str:
    if name in ("message_id", "views", "forwards", "has_media"):
        return "INTEGER"
    if name in ("date_unix", "fetched_at_unix"):
        return "REAL"
    return "TEXT"


def _serialize_cell(name: str, value: object | None) -> object | None:
    if value is None:
        return None
    if name in _ENTRY_JSON_COLUMNS:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, str):
            return value
    return value


def _create_report_db(
    dest: Path,
    production_company: str,
    generated_at: str,
    send_to_name: str,
    send_to_email: str,
    entry_columns: list[str],
    entries: list[dict[str, object]],
) -> None:
    if dest.exists():
        dest.unlink()

    con = sqlite3.connect(str(dest))
    try:
        con.execute(
            """
            CREATE TABLE report_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                production_company TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                send_to_name TEXT NOT NULL,
                send_to_email TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            INSERT INTO report_meta (
                id, production_company, generated_at, send_to_name, send_to_email
            ) VALUES (1, ?, ?, ?, ?)
            """,
            (production_company, generated_at, send_to_name, send_to_email),
        )

        col_defs = ", ".join(
            f"{name} {_sql_type_for_column(name)}" for name in entry_columns
        )
        con.execute(f"CREATE TABLE entries ({col_defs})")

        placeholders = ", ".join("?" for _ in entry_columns)
        insert_sql = f"INSERT INTO entries ({', '.join(entry_columns)}) VALUES ({placeholders})"
        for entry in entries:
            entry["report_to"] = send_to_email
            entry["report_sent"] = "false"
            row = tuple(
                _serialize_cell(name, entry.get(name)) for name in entry_columns
            )
            con.execute(insert_sql, row)

        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_entries_channel "
            "ON entries(channel_handle, message_id)"
        )
        con.commit()
    finally:
        con.close()


def write_reports(
    entry_columns: list[str],
    grouped: dict[str, list[dict[str, object]]],
    reportable_order: list[str],
    contacts: dict[str, dict[str, str]],
    reports_dir: Path,
    generated_at: str,
    timestamp_slug: str,
) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for company in reportable_order:
        entries = grouped.get(company) or []
        if not entries:
            continue

        contact = contacts[_normalize_key(company)]
        send_to_name, send_to_email = contact["name"], contact["email"]

        dest = reports_dir / f"{_filename_slug(company)}_{timestamp_slug}.sqlite"
        _create_report_db(
            dest,
            company,
            generated_at,
            send_to_name,
            send_to_email,
            entry_columns,
            entries,
        )
        written.append(dest)
    return written


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create per–production-company SQLite reports from hydrated posts.",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Hydrated SQLite (default: common/hydrated_channels.sqlite).",
    )
    p.add_argument(
        "--contacts",
        type=Path,
        default=None,
        help="Recipient contacts JSON (default: common/report_contacts.json).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for report SQLite files (default: common/reports/).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hydrated_path = (
        args.input.expanduser().resolve()
        if args.input
        else default_hydrated_db()
    )
    contacts_path = (
        args.contacts.expanduser().resolve()
        if args.contacts
        else default_contacts_path()
    )
    reports_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else default_reports_dir()
    )

    if not hydrated_path.is_file():
        raise SystemExit(f"Input database not found: {hydrated_path}")
    if not contacts_path.is_file():
        raise SystemExit(f"Contacts file not found: {contacts_path}")

    reportable_order, contacts = load_contacts(contacts_path)
    if not reportable_order:
        raise SystemExit(f"No reportable production companies in {contacts_path}")

    now = datetime.now(timezone.utc)
    generated_at = now.isoformat()
    timestamp_slug = now.strftime("%Y%m%d_%H%M%S")

    con = sqlite3.connect(str(hydrated_path))
    try:
        entry_columns, grouped = group_posts_by_company(
            con, reportable_order, contacts
        )
    finally:
        con.close()

    if not grouped:
        sys.stderr.write(
            "No posts matched a production company listed in report_contacts.json.\n"
        )
        return

    written = write_reports(
        entry_columns,
        grouped,
        reportable_order,
        contacts,
        reports_dir,
        generated_at,
        timestamp_slug,
    )
    for path in written:
        print(path)
    sys.stderr.write(f"Wrote {len(written)} report(s) to {reports_dir}\n")


if __name__ == "__main__":
    main()
