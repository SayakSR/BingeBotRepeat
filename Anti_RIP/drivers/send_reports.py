#!/usr/bin/env python3
"""
Send pending infringement reports via Mailgun.

Scans ``common/reports/*.sqlite``. For each file, if any ``entries`` row has
``report_sent = 'false'``, sends one email to ``report_to`` with a summary,
a list of breached titles/channels/URLs, the ``.sqlite`` file attached, then
sets ``report_sent = 'true'`` on success. Files where every row is already
``true`` are skipped.

------------------------------------------------------------------------------
Mailgun setup (transactional Sending API).

  Overview, signup, pricing, dashboards, Documentation, SDKs, and Help Center
  navigation all start from the Mailgun homepage: https://www.mailgun.com/

  Mailgun promotes developer-first transactional APIs (HTTP, SMTP), validation,
  delivery analytics, enterprise plans, and integrations. Acceptable use limits
  and compliance expectations apply --- read Terms of Service plus Acceptable
  Use Policy on their site before automating outbound mail.

Configuration checklist for AntiRIP:

  1. Log into Mailgun Dashboard, add a Sending Domain, and paste the DNS DKIM /
     SPF records into your registrar until Mailgun shows "Verified". Sandbox
     domains normally allow only Authorized Recipients --- add test inboxes until
     a production domain verifies.

  2. Navigate to Sending / Domain settings (labels vary between dashboard
     revisions) and create or rotate a Private API key. Typical format
     ``key-xxxxxxxx``. Store it only inside ``common/mail_config.json`` on the
     operator machine --- never git-commit keys.

  3. Populate ``base_url`` with the HTTPS API host for your Mailgun region.
     Common values:

       ``https://api.mailgun.net`` (US-hosted accounts)
       ``https://api.eu.mailgun.net`` (EU-hosted accounts)

     This helper POST multipart form data (text + sqlite attachment) to:

       ``{base_url}/v3/{domain}/messages``

     Authenticate with HTTP Basic auth: username literal ``api`` and password
     equal to the Private API key. Details mirror Mailgun Messaging API docs
     linked from Documentation on https://www.mailgun.com/

  4. Copy ``domain`` exactly from the Sending Domains panel (sandbox subdomains vs
     your verified mailing domain --- Mailgun Dashboard shows required format).

  5. Align ``from_email`` with Mailgun-approved senders for ``domain``. Sandbox
     examples resemble ``noreply@sandboxxxxxxxxx.mailgun.org``; verified
     domains use addresses on your hostname, e.g. ``Alerts <noreply@mg.example.com>``.

  6. ``cp common/mail_config.example.json common/mail_config.json`` --- fill keys
     ``api_key``, ``domain``, ``base_url``, ``from_email`` from the Dashboard.

Smoke-test every change with ``python3 drivers/send_reports.py --dry-run``.

Dependencies: python ``requests`` (see repo ``requirements.txt``) plus
``common/mail_config.json``.

  python3 drivers/send_reports.py --dry-run
  python3 drivers/send_reports.py
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from html import escape
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent

REPORT_SENT_FALSE = "false"
REPORT_SENT_TRUE = "true"


def _common_dir() -> Path:
    return _REPO_ROOT / "common"


def default_reports_dir() -> Path:
    return _common_dir() / "reports"


def default_mail_config() -> Path:
    return _common_dir() / "mail_config.json"


def load_mail_config(path: Path) -> dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object")
    required = ("api_key", "domain", "base_url", "from_email")
    missing = [k for k in required if not str(raw.get(k) or "").strip()]
    if missing:
        raise ValueError(f"{path}: missing required keys: {', '.join(missing)}")
    return {k: str(raw[k]).strip() for k in required}


def _is_report_sent(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() == REPORT_SENT_TRUE


def _ensure_report_sent_column(con: sqlite3.Connection) -> None:
    cols = _entry_columns(con)
    if "report_sent" not in cols:
        con.execute(
            f"ALTER TABLE entries ADD COLUMN report_sent TEXT "
            f"NOT NULL DEFAULT '{REPORT_SENT_FALSE}'"
        )
        con.commit()


def _pending_entries(con: sqlite3.Connection) -> list[sqlite3.Row]:
    con.row_factory = sqlite3.Row
    cols = _entry_columns(con)
    rows = con.execute("SELECT * FROM entries").fetchall()
    if "report_sent" not in cols:
        return list(rows)
    return [r for r in rows if not _is_report_sent(r["report_sent"])]


def _entry_columns(con: sqlite3.Connection) -> list[str]:
    return [str(r[1]) for r in con.execute("PRAGMA table_info(entries)")]


def _report_meta(con: sqlite3.Connection) -> dict[str, str]:
    row = con.execute(
        """
        SELECT production_company, generated_at, send_to_name, send_to_email
        FROM report_meta WHERE id = 1
        """
    ).fetchone()
    if row is None:
        return {}
    return {
        "production_company": str(row[0] or ""),
        "generated_at": str(row[1] or ""),
        "send_to_name": str(row[2] or ""),
        "send_to_email": str(row[3] or ""),
    }


def _cell_str(row: sqlite3.Row, col: str) -> str:
    if col not in row.keys():
        return ""
    val = row[col]
    if val is None:
        return ""
    return str(val).strip()


def _channel_display(row: sqlite3.Row) -> str:
    handle = _cell_str(row, "channel_handle")
    if handle:
        return handle if handle.startswith("@") else f"@{handle}"
    return _cell_str(row, "channel_link") or "unknown channel"


def _channel_url(row: sqlite3.Row) -> str:
    link = _cell_str(row, "channel_link")
    if link:
        return link
    handle = _cell_str(row, "channel_handle").lstrip("@")
    if handle:
        return f"https://t.me/{handle}"
    return ""


def _content_label(row: sqlite3.Row) -> str:
    title = _cell_str(row, "infringed_title") or "Unknown title"
    year = _cell_str(row, "release_year")
    if year:
        return f"{title} ({year})"
    return title


def _unique_channel_count(rows: list[sqlite3.Row]) -> int:
    keys: set[str] = set()
    for row in rows:
        handle = _cell_str(row, "channel_handle").lower()
        if handle:
            keys.add(handle)
            continue
        link = _cell_str(row, "channel_link").lower()
        if link:
            keys.add(link)
    return len(keys)


def _build_email_bodies(
    meta: dict[str, str],
    rows: list[sqlite3.Row],
) -> tuple[str, str, str, str]:
    company = meta.get("production_company") or "Unknown"
    generated = meta.get("generated_at") or ""
    to_email = _cell_str(rows[0], "report_to") or meta.get("send_to_email") or ""
    if not to_email:
        raise ValueError("No report_to / send_to_email for pending entries")

    channel_count = _unique_channel_count(rows)
    infringement_count = len(rows)
    channel_word = "channel" if channel_count == 1 else "channels"
    time_word = "time" if infringement_count == 1 else "times"

    subject = f"AntiRIP infringement report — {company}"
    if generated:
        subject += f" — {generated[:10]}"

    summary = (
        f"{channel_count} {channel_word} infringed content belonging to your "
        f"production company {company} {infringement_count} {time_word}."
    )

    plain_lines = [
        summary,
        "",
        "The full report is attached as a SQLite database.",
        "",
        "Breached content, channels, and URLs:",
        "",
    ]
    html_items: list[str] = []

    for i, row in enumerate(rows, 1):
        content = _content_label(row)
        channel = _channel_display(row)
        channel_url = _channel_url(row)
        post_url = _cell_str(row, "post_link")

        plain_lines.append(f"{i}. {content}")
        plain_lines.append(f"   Channel: {channel}")
        if channel_url:
            plain_lines.append(f"   Channel URL: {channel_url}")
        if post_url:
            plain_lines.append(f"   Post URL: {post_url}")
        plain_lines.append("")

        html_bits = [
            f"<strong>{i}. {escape(content)}</strong><br>",
            f"Channel: {escape(channel)}<br>",
        ]
        if channel_url:
            esc_url = escape(channel_url)
            html_bits.append(
                f'Channel URL: <a href="{esc_url}">{esc_url}</a><br>'
            )
        if post_url:
            esc_post = escape(post_url)
            html_bits.append(f'Post URL: <a href="{esc_post}">{esc_post}</a><br>')
        html_items.append(f"<li>{''.join(html_bits)}</li>")

    plain = "\n".join(plain_lines).rstrip() + "\n"
    html = (
        f"<p>{escape(summary)}</p>"
        f"<p>The full report is attached as a SQLite database.</p>"
        f"<p><strong>Breached content, channels, and URLs:</strong></p>"
        f"<ol>{''.join(html_items)}</ol>"
    )
    return to_email, subject, plain, html


def _format_mailgun_to(email: str, display_name: str | None = None) -> str:
    if display_name and display_name.strip():
        return f"{display_name.strip()} <{email}>"
    return email


def send_via_mailgun(
    config: dict[str, str],
    to_email: str,
    subject: str,
    text: str,
    html: str,
    attachment_path: Path,
    *,
    to_name: str | None = None,
) -> dict[str, object]:
    """
    POST to Mailgun ``/v3/{domain}/messages`` (same pattern as official API docs).
    """
    import requests  # noqa: PLC0415

    base = config["base_url"].rstrip("/")
    url = f"{base}/v3/{config['domain']}/messages"
    to_field = _format_mailgun_to(to_email, to_name)

    with attachment_path.open("rb") as attachment_file:
        response = requests.post(
            url,
            auth=("api", config["api_key"]),
            data={
                "from": config["from_email"],
                "to": to_field,
                "subject": subject,
                "text": text,
                "html": html,
            },
            files=[
                (
                    "attachment",
                    (
                        attachment_path.name,
                        attachment_file,
                        "application/x-sqlite3",
                    ),
                )
            ],
            timeout=120,
        )

    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        err_body = e.response.text if e.response is not None else str(e)
        raise RuntimeError(
            f"Mailgun HTTP {e.response.status_code if e.response else '?'}: {err_body}"
        ) from e

    return response.json()


def _mark_entries_sent(con: sqlite3.Connection, rows: list[sqlite3.Row]) -> None:
    _ensure_report_sent_column(con)
    has_pk = "channel_handle" in rows[0].keys() and "message_id" in rows[0].keys()
    if has_pk:
        for row in rows:
            con.execute(
                """
                UPDATE entries SET report_sent = ?
                WHERE channel_handle = ? AND message_id = ?
                """,
                (REPORT_SENT_TRUE, row["channel_handle"], row["message_id"]),
            )
    else:
        con.execute("UPDATE entries SET report_sent = ?", (REPORT_SENT_TRUE,))
    con.commit()


def process_report_file(
    path: Path,
    mail_config: dict[str, str],
    *,
    dry_run: bool,
) -> str:
    try:
        con = sqlite3.connect(str(path))
    except sqlite3.DatabaseError as e:
        raise RuntimeError(f"not a valid SQLite database: {e}") from e
    try:
        con.row_factory = sqlite3.Row
        _ensure_report_sent_column(con)
        pending = _pending_entries(con)
        if not pending:
            return "skip"

        meta = _report_meta(con)
        to_email, subject, text, html = _build_email_bodies(meta, pending)

        if dry_run:
            channel_count = _unique_channel_count(pending)
            sys.stderr.write(
                f"[dry-run] {path.name} → {to_email} "
                f"({channel_count} channels, {len(pending)} infringements)\n"
                f"  subject: {subject}\n"
                f"  attachment: {path.name}\n"
            )
            return "dry-run"

        result = send_via_mailgun(
            mail_config,
            to_email,
            subject,
            text,
            html,
            path,
            to_name=meta.get("send_to_name") or None,
        )

        _mark_entries_sent(con, pending)
        msg_id = result.get("id", result)
        sys.stderr.write(f"Sent {path.name} → {to_email} ({msg_id})\n")
        return "sent"
    finally:
        con.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Send pending SQLite reports via Mailgun.")
    p.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Directory of report .sqlite files (default: common/reports/).",
    )
    p.add_argument(
        "--mail-config",
        type=Path,
        default=None,
        help="Mailgun config JSON (default: common/mail_config.json).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be sent without calling Mailgun or updating rows.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of report files to process.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    reports_dir = (
        args.reports_dir.expanduser().resolve()
        if args.reports_dir
        else default_reports_dir()
    )
    mail_path = (
        args.mail_config.expanduser().resolve()
        if args.mail_config
        else default_mail_config()
    )

    if not reports_dir.is_dir():
        raise SystemExit(f"Reports directory not found: {reports_dir}")
    if not mail_path.is_file():
        raise SystemExit(f"Mail config not found: {mail_path}")

    mail_config = load_mail_config(mail_path)
    paths = sorted(
        p for p in reports_dir.glob("*.sqlite") if not p.name.startswith(".")
    )
    if args.limit is not None:
        paths = paths[: max(0, args.limit)]

    if not paths:
        sys.stderr.write(f"No .sqlite reports in {reports_dir}\n")
        return

    counts = {"sent": 0, "skip": 0, "dry-run": 0, "error": 0}
    for path in paths:
        try:
            outcome = process_report_file(path, mail_config, dry_run=args.dry_run)
            counts[outcome] = counts.get(outcome, 0) + 1
            if outcome in ("sent", "dry-run"):
                print(path)
        except Exception as e:
            counts["error"] += 1
            print(f"ERROR {path.name}: {e}", file=sys.stderr)

    sys.stderr.write(
        f"Done: sent={counts.get('sent', 0)} skipped={counts.get('skip', 0)} "
        f"dry-run={counts.get('dry-run', 0)} errors={counts.get('error', 0)}\n"
    )
    if counts.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
