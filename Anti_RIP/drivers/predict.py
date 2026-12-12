#!/usr/bin/env python3
"""
Batch classify every non-empty posts.text row from common/hydrated_channels.sqlite.

When ``posts.translated_en`` exists (see ``translation_layer.py``), classification
uses that English text; otherwise it uses ``text``.

Adds ``posts.predicted_json`` to the same database (default:
``common/hydrated_channels.sqlite``) via ``ALTER TABLE`` when missing, then stores
each classification there.

``--resume`` skips posts that already have a non-null ``predicted_json``.

  python drivers/predict.py
  python drivers/predict.py --input common/hydrated_channels.sqlite --limit 50
  python drivers/predict.py --resume

Requires GPU + deps: pip install -r requirements.txt.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent


def _common_dir() -> Path:
    return _REPO_ROOT / "common"


def default_hydrated_db() -> Path:
    return _common_dir() / "hydrated_channels.sqlite"


def _suppress_predict_library_noise() -> None:
    """Must run before importing Unsloth / Transformers."""

    from unsloth_compile_location import ensure_unsloth_compile_location  # noqa: PLC0415

    ensure_unsloth_compile_location()

    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ.setdefault("TQDM_DISABLE", "1")
    # attn_mask deprecation: ignore by issuing module so message-regex drift doesn't matter
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module=r"transformers\.modeling_attn_mask_utils",
    )


@contextmanager
def _muted_std_streams() -> object:
    devnull_w = open(os.devnull, "w", encoding="utf-8")
    prev_out, prev_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = devnull_w
    try:
        yield
    finally:
        sys.stdout = prev_out
        sys.stderr = prev_err
        devnull_w.close()


# Columns selected from hydrate_channels ``posts`` (optional ``translated_en`` appended in fetch).
_SYNC_POST_COLUMNS = (
    "depth",
    "shared_by",
    "channel_link",
    "channel_handle",
    "message_id",
    "date_unix",
    "text",
    "views",
    "forwards",
    "reactions",
    "has_media",
    "post_link",
    "fetched_at_unix",
)


def _hydrated_posts_column_names(con: sqlite3.Connection) -> frozenset[str]:
    cur = con.execute("PRAGMA table_info(posts)")
    return frozenset(str(r[1]) for r in cur.fetchall())


def ensure_predicted_json_column(con: sqlite3.Connection) -> None:
    master = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='posts'"
    ).fetchone()
    if master is None:
        raise SystemExit(
            "No posts table in database. Run hydrate_channels.py to build "
            "common/hydrated_channels.sqlite first."
        )
    cols = _hydrated_posts_column_names(con)
    if "predicted_json" not in cols:
        con.execute("ALTER TABLE posts ADD COLUMN predicted_json TEXT")
        con.commit()


def fetch_posts(con: sqlite3.Connection) -> tuple[list[tuple[object, ...]], bool]:
    """Returns (rows, has_translated_en). Rows include ``translated_en`` last when present."""
    hydrated_cols = _hydrated_posts_column_names(con)
    has_tr = "translated_en" in hydrated_cols
    cols = ", ".join(_SYNC_POST_COLUMNS)
    if has_tr:
        cols += ", translated_en"
    rows = con.execute(
        f"""
        SELECT {cols}
        FROM posts
        WHERE text IS NOT NULL AND trim(text) <> ''
        ORDER BY channel_handle, message_id
        """
    ).fetchall()
    out: list[tuple[object, ...]] = []
    for row in rows:
        text_val = row[6]
        if text_val is None or not str(text_val).strip():
            continue
        out.append(row)
    return out, has_tr


def load_resume_skip_keys(con: sqlite3.Connection) -> set[tuple[str, int]]:
    try:
        cur = con.execute(
            "SELECT channel_handle, message_id FROM posts WHERE predicted_json IS NOT NULL"
        )
    except sqlite3.OperationalError:
        return set()
    return {(str(r[0]), int(r[1])) for r in cur.fetchall()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Classify hydrated posts; write predicted_json on the same SQLite DB."
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Hydrated SQLite (default: common/hydrated_channels.sqlite).",
    )
    p.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="LoRA checkpoint dir (omit = search; first: model/unsloth_telegram_labels).",
    )
    p.add_argument(
        "--base-model",
        type=str,
        default="unsloth/Llama-3.2-1B-Instruct",
        help="HF Hub id OR local snapshot directory.",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--no-4bit", action="store_true", help="Disable 4-bit base load.")
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--limit", type=int, default=None, help="Max posts to classify (after filters).")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip posts that already have a non-null predicted_json.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hydrated_path = args.input.expanduser().resolve() if args.input else default_hydrated_db()

    if not hydrated_path.is_file():
        raise SystemExit(f"Input database not found: {hydrated_path}")

    from single_test_sample import (  # noqa: PLC0415
        resolve_adapter,
        try_parse_output,
        validate_adapter_bundle,
        build_user_message,
        silence_transformers_max_new_tokens_max_length_clash_warning,
    )

    _suppress_predict_library_noise()

    try:
        with _muted_std_streams():
            import torch

            import unsloth  # noqa: F401
            from peft import PeftModel
            from unsloth import FastLanguageModel
            try:
                from transformers.utils import logging as transformers_logging  # noqa: PLC0415

                transformers_logging.set_verbosity_error()
            except Exception:
                pass

    except ImportError as e:
        raise SystemExit(
            "Missing deps. Install categorization_model/requirements.txt "
            f"(GPU + CUDA): {e}"
        )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — load the model on GPU.")

    adapter_path, searched = resolve_adapter(args.adapter)
    if args.adapter is not None and not adapter_path.is_dir():
        raise SystemExit(f"--adapter is not a directory: {adapter_path}")
    if args.adapter is None and not adapter_path.is_dir():
        tries = "\n  ".join(str(p) for p in searched)
        raise SystemExit(
            "Adapter directory not found.\n"
            f"Tried (in order):\n  {tries}\n\n"
            "Pass:  --adapter /path/to/unsloth_telegram_labels "
            "(or place it at model/unsloth_telegram_labels)"
        )

    bad, _ = validate_adapter_bundle(adapter_path)
    if bad:
        msg = (
            f"{adapter_path} missing expected checkpoint files.\n"
            "Missing:\n  - "
        )
        raise SystemExit(msg + "\n  - ".join(bad))

    con = sqlite3.connect(str(hydrated_path))
    try:
        ensure_predicted_json_column(con)
        posts, has_translated_en = fetch_posts(con)
        if args.resume:
            skip_done = load_resume_skip_keys(con)
            posts = [r for r in posts if (str(r[3]), int(r[4])) not in skip_done]
        if args.limit is not None:
            posts = posts[: max(0, args.limit)]

        total = len(posts)
        if total == 0:
            return

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        load_4bit = not args.no_4bit

        with _muted_std_streams():
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=args.base_model,
                max_seq_length=args.max_seq_length,
                dtype=None if load_4bit else dtype,
                load_in_4bit=load_4bit,
                token=None,
            )
            model = PeftModel.from_pretrained(model, str(adapter_path))

        tok_cfg = adapter_path / "tokenizer_config.json"
        if tok_cfg.is_file():
            from transformers import AutoTokenizer  # noqa: PLC0415

            with _muted_std_streams():
                tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), use_fast=True)
        FastLanguageModel.for_inference(model)
        silence_transformers_max_new_tokens_max_length_clash_warning()

        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id
        if pad_id is None:
            pad_id = eos_id

        pad_token_id_arg = pad_id
        eos_token_id_arg = eos_id

        _progress_prefix = "Detection and categorization model running: "
        # Room for "i/total (100.0%)" and trailing pad
        _progress_line_width = len(_progress_prefix) + len(str(total)) * 2 + 1 + 20
        for i, prow in enumerate(posts, start=1):
            ch_handle = prow[3]
            msg_id = int(prow[4])
            post_text = prow[6]
            translated_en = prow[13] if has_translated_en else None

            te = (
                str(translated_en).strip()
                if translated_en is not None and str(translated_en).strip()
                else ""
            )
            infer_text = te if te else str(post_text)
            user_msg = build_user_message(infer_text)
            messages = [{"role": "user", "content": user_msg}]
            input_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                with torch.inference_mode():
                    out_tensor = model.generate(
                        input_ids,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=args.temperature > 0,
                        temperature=max(args.temperature, 1e-5),
                        top_p=args.top_p,
                        pad_token_id=pad_token_id_arg,
                        eos_token_id=eos_token_id_arg,
                    )

            prompt_len = int(input_ids.shape[1])
            gen_ids = out_tensor[0][prompt_len:]
            raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            parsed, _ = try_parse_output(raw_text)
            pred_blob = json.dumps(parsed, ensure_ascii=False) if parsed is not None else None

            con.execute(
                """
                UPDATE posts SET predicted_json = ?
                WHERE channel_handle = ? AND message_id = ?
                """,
                (pred_blob, ch_handle, msg_id),
            )
            con.commit()
            pct = 100.0 * i / total
            sys.stderr.write(
                f"\r{_progress_prefix}{i}/{total} ({pct:.1f}%)".ljust(_progress_line_width)
            )
            sys.stderr.flush()
        sys.stderr.write("\n")
        sys.stderr.flush()
    finally:
        con.close()


if __name__ == "__main__":
    main()
