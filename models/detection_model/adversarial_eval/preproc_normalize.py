#!/usr/bin/env python3
"""Normalize Unicode confusables, invisibles, and common leetspeak."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

ZERO_WIDTH_CHARS = {
    "\u00ad", "\u034f", "\u061c", "\u180e", "\u200b", "\u200c", "\u200d",
    "\u200e", "\u200f", "\u2060", "\u2061", "\u2062", "\u2063", "\u2064",
    "\u2800", "\ufeff",
}

CONFUSABLES: dict[str, str] = {
    # Cyrillic
    "А": "A", "а": "a", "В": "B", "в": "b", "С": "C", "с": "c",
    "Е": "E", "е": "e", "Н": "H", "н": "h", "І": "I", "і": "i",
    "Ї": "I", "ї": "i", "Ј": "J", "ј": "j", "К": "K", "к": "k",
    "М": "M", "м": "m", "О": "O", "о": "o", "Р": "P", "р": "p",
    "Ѕ": "S", "ѕ": "s", "Т": "T", "т": "t", "Х": "X", "х": "x",
    "Ү": "Y", "ү": "y", "Ь": "b", "Ы": "bl", "Ё": "E", "ё": "e",
    "Д": "A", "Є": "E", "є": "e", "П": "N", "п": "n", "Ш": "W",
    "ш": "w", "Ѳ": "O", "ѳ": "o", "Ѵ": "V", "ѵ": "v", "Ғ": "F",
    "ғ": "f", "Һ": "H", "һ": "h",
    # Greek
    "Α": "A", "α": "a", "Β": "B", "β": "b", "Ε": "E", "ε": "e",
    "Ζ": "Z", "ζ": "z", "Η": "H", "η": "n", "Ι": "I", "ι": "i",
    "Κ": "K", "κ": "k", "Μ": "M", "μ": "u", "Ν": "N", "ν": "v",
    "Ο": "O", "ο": "o", "Ρ": "P", "ρ": "p", "Τ": "T", "τ": "t",
    "Υ": "Y", "υ": "u", "Χ": "X", "χ": "x", "ω": "w",
    # Latin-like symbols
    "Ⅰ": "I", "ℓ": "l", "ɒ": "a", "ɡ": "g", "ı": "i", "ſ": "s",
    "ʋ": "v", "Ɓ": "B", "Ƅ": "b", "ƅ": "b", "Ƈ": "C", "ƈ": "c",
    "Ɖ": "D", "Ɗ": "D", "Ǝ": "E", "Ɛ": "E", "Ƒ": "F", "ƒ": "f",
    "Ɠ": "G", "Ƙ": "K", "ƙ": "k", "Ɯ": "W", "ɯ": "w", "Ɲ": "N",
    "ƞ": "n", "Ɵ": "O", "ʘ": "O", "Ƥ": "P", "ƥ": "p", "Ʀ": "R",
    "Ƨ": "S", "ƨ": "s", "Ʃ": "E", "Ƭ": "T", "Ʊ": "U", "Ƴ": "Y",
    "ƴ": "y", "Ƶ": "Z", "ƶ": "z", "Æ": "AE", "æ": "ae",
    "Œ": "OE", "œ": "oe", "ß": "B", "ẞ": "B", "Ð": "D", "ð": "d",
    "Þ": "TH", "þ": "th", "Ø": "O", "ø": "o",
}

# NFKC normally handles fullwidth characters; retain explicit mappings as a
# safety net and fold Latin letters with removable diacritics.
CONFUSABLES.update(
    {chr(0xFF21 + i): chr(ord("A") + i) for i in range(26)}
)
CONFUSABLES.update(
    {chr(0xFF41 + i): chr(ord("a") + i) for i in range(26)}
)
CONFUSABLES.update(
    {chr(0xFF10 + i): chr(ord("0") + i) for i in range(10)}
)


def _latin_diacritic_folds() -> dict[str, str]:
    folds: dict[str, str] = {}
    for start, end in ((0x00C0, 0x024F), (0x1E00, 0x1EFF)):
        for codepoint in range(start, end + 1):
            char = chr(codepoint)
            if "LATIN" not in unicodedata.name(char, ""):
                continue
            decomposed = unicodedata.normalize("NFKD", char)
            base = "".join(c for c in decomposed if not unicodedata.combining(c))
            if base and base.isascii() and base.isalpha():
                folds[char] = base
    return folds


CONFUSABLES.update(_latin_diacritic_folds())

LEET_MAP = {
    "4": "A", "3": "E", "1": "I", "0": "O", "5": "S",
    "8": "B", "7": "T", "6": "G",
}

# Single-char currency/symbol stand-ins. Fold only when letters are also
# present (C@$H, H€LL0). Pure amounts like $5 / €10 stay untouched.
SYMBOL_SINGLE_MAP = {
    "$": "S",
    "€": "E",
    "£": "E",
}

# Multi-char ASCII-art letter drawings.
# Matching is longest-first left-to-right; that is enough for this small set,
# but denser/overlapping pattern sets may later need a trie or DP matcher.
#
# Tiers (generic gate — not attack-specific):
#   strong  — distinctive (usually len >= 3); fire whenever present
#   weak    — short/punct-like; need letter+art, art-heavy, or >=2 art chars
#   special — I-I (H); needs obfuscation context, not bare I-I alone
_ART_CHARSET = set("|\\/_<>[]-")

SYMBOL_MULTI_STRONG: dict[str, str] = {
    "|\\/|": "M",
    "\\/\\/": "W",
    "|\\|": "N",
    "|_|": "U",
    "|-|": "H",
    "/-\\": "A",
}
SYMBOL_MULTI_WEAK: dict[str, str] = {
    "|_": "L",
    "[]": "O",
    "_|": "J",
    "_]": "J",
    "|)": "D",
    "|(": "K",
    "|<": "K",
    "|3": "B",
    "/\\": "A",
}
SYMBOL_MULTI_SPECIAL: dict[str, str] = {
    "I-I": "H",
}

# Longest pattern first for the matcher.
_SYMBOL_MULTI_PATTERNS: list[tuple[str, str, str]] = sorted(
    (
        *[(p, r, "strong") for p, r in SYMBOL_MULTI_STRONG.items()],
        *[(p, r, "weak") for p, r in SYMBOL_MULTI_WEAK.items()],
        *[(p, r, "special") for p, r in SYMBOL_MULTI_SPECIAL.items()],
    ),
    key=lambda item: len(item[0]),
    reverse=True,
)

MEDIA_ALLOWLIST_PATTERNS = [
    re.compile(r"^\d+(\.\d+)?\s*(K|M|G|T|P)(B|b|bit|bits)?$", re.I),
    re.compile(r"^\d{3,5}p$", re.I),
    re.compile(r"^[148]k$", re.I),
    re.compile(r"^uhd$|^fhd$|^qhd$|^hd$|^sd$", re.I),
    re.compile(
        r"^(x264|x265|h\.?264|h\.?265|hevc|avc|av1|vp9|aac|ac3|eac3|"
        r"dts|flac|mkv|mp4|avi|webm|bluray|blu-ray|webrip|web-dl|"
        r"bdrip|brrip|hdrip|dvdrip|cam|ts|tc|screener|remux)$",
        re.I,
    ),
    re.compile(r"^s\d{1,2}e\d{1,3}$", re.I),
    re.compile(r"^e(p)?\d{1,3}$", re.I),
    re.compile(r"^(19|20)\d{2}$"),
    re.compile(r"^\d+(\.\d+)?\s*(kbps|mbps|fps|hz)$", re.I),
    re.compile(r"^\d{2,3}fps$", re.I),
    re.compile(r"^ipv[46]?$", re.I),
    re.compile(r"^(\d{1,3}\.){3}\d{1,3}$"),
    re.compile(r"^[0-9a-f]{0,4}(:[0-9a-f]{0,4}){2,7}$", re.I),
    re.compile(r"^(rtx|gtx|rx)?\d{3,4}(ti|xt)?$", re.I),
    re.compile(r"^i[3579]-\d{3,5}[a-z]*$", re.I),
]

MEDIA_ALLOWLIST_SUBSTRINGS = (
    "kbps", "mbps", "gbps", "bluray", "blu-ray", "x265", "x264",
    "hevc", "webrip", "web-dl", "bdrip", "1080p", "720p", "480p",
    "2160p", "ipv4", "ipv6",
)

_UNIT_BODY = (
    r"ft|in|cm|mm|km|mi|yd|m|kg|mg|lbs|lb|oz|g|t|"
    r"ml|litres|liters|litre|liter|gal|l|mph|kph|km/?h|"
    r"hrs|hr|mins|min|secs|sec|ms|h|kw|hp|iq|rm|psi|rpm|"
    r"°c|°f|v|a|w"
)
UNIT_ALLOWLIST_PATTERNS = [
    re.compile(rf"^\d+(\.\d+)?\s*({_UNIT_BODY})$", re.I),
    re.compile(r"^\d+(\.\d+)?x$", re.I),
    re.compile(r"^[2-5]d$", re.I),
]

COMMON_ALLOWLIST_PATTERNS = [
    # Lowercase only, so adversarial 4ND is decoded to AND.
    re.compile(r"^\d+(st|nd|rd|th)$"),
    re.compile(r"^\d{2}s$", re.I),
    re.compile(r"^(1[7-9]|20)\d{2}s$", re.I),
    re.compile(r"^ww[123]$", re.I),
    re.compile(r"^\d+-year-olds?$", re.I),
    re.compile(r"^\d{1,2}(:\d{2})?\s*(am|pm)$", re.I),
    re.compile(r"^\d+(\.\d+)?/(min|mins|sec|secs|hr|hrs|h|day|days)$", re.I),
    re.compile(r"^[$€£]\d[\d,]*(?:\.\d+)?(?:-[a-z0-9]+)*$", re.I),
]

MODEL_ALLOWLIST_PATTERNS = [
    re.compile(r"^(ak|ar)-?\d{2,3}$", re.I),
    re.compile(r"^f-\d{1,2}$", re.I),
    re.compile(r"^ps[1-5]$", re.I),
    re.compile(r"^(hoi|eu|ck)[2-5]$", re.I),
    re.compile(r"^mh\d{2,3}$", re.I),
    re.compile(r"^[48]chan$", re.I),
    re.compile(r"^\d{2,3}mags?$", re.I),
    re.compile(r"^\d{3}'?s$", re.I),
]

_TOKEN_RE = re.compile(r"\S+|\s+")
_LIST_PREFIX_RE = re.compile(r"^(\d+[).])([A-Za-z].*)$")


def nfkc_normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _is_emoji_like(char: str) -> bool:
    if not char:
        return False
    codepoint = ord(char)
    return (
        0x1F300 <= codepoint <= 0x1FAFF
        or 0x2600 <= codepoint <= 0x27BF
        or 0x1F000 <= codepoint <= 0x1F2FF
        or unicodedata.category(char) in {"So", "Sk"}
    )


def remove_invisible_chars(text: str) -> str:
    out: list[str] = []
    for index, char in enumerate(text):
        if char == "\u200d":
            previous = out[-1] if out else ""
            following = text[index + 1] if index + 1 < len(text) else ""
            if _is_emoji_like(previous) and _is_emoji_like(following):
                out.append(char)
            continue
        if char in ZERO_WIDTH_CHARS:
            continue
        if unicodedata.category(char) in {"Cf", "Cc"} and char not in "\n\r\t":
            continue
        out.append(char)
    return "".join(out)


def _script_name(char: str) -> str | None:
    if not char or not char.isalpha():
        return None
    name = unicodedata.name(char, "")
    for script in (
        "LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "ARMENIAN",
        "GEORGIAN", "DEVANAGARI", "HANGUL", "HIRAGANA", "KATAKANA",
        "CJK", "THAI", "MYANMAR", "ETHIOPIC",
    ):
        if name.startswith(script):
            return script
    codepoint = ord(char)
    if 0x0400 <= codepoint <= 0x04FF:
        return "CYRILLIC"
    if 0x0370 <= codepoint <= 0x03FF:
        return "GREEK"
    if 0x0041 <= codepoint <= 0x007A or 0x00C0 <= codepoint <= 0x024F:
        return "LATIN"
    return "OTHER"


def is_mixed_script(token: str) -> bool:
    scripts = {_script_name(char) for char in token if char.isalpha()}
    scripts.discard(None)
    return len(scripts) >= 2


def apply_confusables(token: str) -> str:
    return "".join(CONFUSABLES.get(char, char) for char in token)


def has_letter_digit_mix(token: str) -> bool:
    return any(char.isalpha() for char in token) and any(
        char.isdigit() for char in token
    )


def has_letter_symbol_single_mix(token: str) -> bool:
    """True if token mixes letters with $, €, or £ (amounts like $5 excluded)."""
    return any(char.isalpha() for char in token) and any(
        char in SYMBOL_SINGLE_MAP for char in token
    )


def is_media_allowlisted(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return False
    core = stripped.strip("()[]{}<>.,;:!?'\"`|")
    core_hash = core[1:] if core.startswith("#") else core
    patterns = (
        MEDIA_ALLOWLIST_PATTERNS
        + UNIT_ALLOWLIST_PATTERNS
        + COMMON_ALLOWLIST_PATTERNS
        + MODEL_ALLOWLIST_PATTERNS
    )
    if any(pattern.match(core) or pattern.match(core_hash) for pattern in patterns):
        return True
    lowered = core.lower()
    if any(substring in lowered for substring in MEDIA_ALLOWLIST_SUBSTRINGS):
        return True
    if re.search(r"\d+(\.\d+)?\s*(kb|mb|gb|tb)\b", lowered):
        return True
    return bool(re.search(r"\b\d{3,5}p\b", lowered))


def apply_leetspeak(token: str) -> str:
    return "".join(LEET_MAP.get(char, char) for char in token)


def apply_symbol_single(token: str) -> str:
    return "".join(SYMBOL_SINGLE_MAP.get(char, char) for char in token)


def _art_char_count(token: str) -> int:
    return sum(1 for char in token if char in _ART_CHARSET)


def has_letter_art_mix(token: str) -> bool:
    return any(char.isalpha() for char in token) and _art_char_count(token) > 0


def is_art_heavy(token: str) -> bool:
    """Mostly ASCII-art punctuation; little or no letters (e.g. |\\/|, |_|)."""
    if not token:
        return False
    art = _art_char_count(token)
    # A lone '|' or '/' is not enough; need at least two art chars.
    if art < 2:
        return False
    letters = sum(1 for char in token if char.isalpha())
    return letters == 0 or art / len(token) >= 0.5


def _weak_multi_context(token: str) -> bool:
    return (
        has_letter_art_mix(token)
        or is_art_heavy(token)
        or _art_char_count(token) >= 2
    )


def _special_i_i_context(token: str) -> bool:
    """Allow I-I -> H only with obfuscation context, not bare / hyphen-only I-I."""
    core = token.strip("()[]{}<>.,;:!?'\"`")
    if core == "I-I":
        return False
    # Hyphen inside I-I itself is not evidence; require other art or patterns.
    if any(char in "|\\/_<>[]" for char in token):
        return True
    return any(
        pat in token
        for pat in list(SYMBOL_MULTI_STRONG) + list(SYMBOL_MULTI_WEAK)
    )


def apply_symbol_multi(token: str) -> str:
    """
    Longest-match-first ASCII-art letter fold with tiered gates.

    Strong patterns always replace when found. Weak patterns need
    letter+art / art-heavy / >=2 art chars. I-I needs non-bare context.
    """
    weak_ok = _weak_multi_context(token)
    special_ok = _special_i_i_context(token)

    out: list[str] = []
    index = 0
    while index < len(token):
        matched = False
        for pattern, replacement, tier in _SYMBOL_MULTI_PATTERNS:
            if not token.startswith(pattern, index):
                continue
            if tier == "strong":
                allowed = True
            elif tier == "weak":
                allowed = weak_ok
            else:  # special
                allowed = special_ok
            if allowed:
                out.append(replacement)
                index += len(pattern)
                matched = True
                break
        if not matched:
            out.append(token[index])
            index += 1
    return "".join(out)


def _decode_obfuscation(token: str) -> str:
    """symbol_multi -> symbol_single -> digit leet (when each gate applies)."""
    out = apply_symbol_multi(token)
    if has_letter_symbol_single_mix(out):
        out = apply_symbol_single(out)
    if has_letter_digit_mix(out) and not is_media_allowlisted(out):
        out = apply_leetspeak(out)
    return out


def _peel_list_marker(token: str) -> tuple[str, str]:
    match = _LIST_PREFIX_RE.match(token)
    return (match.group(1), match.group(2)) if match else ("", token)


def prep_token(token: str) -> str:
    if not token or token.isspace():
        return token
    out = apply_confusables(token) if is_mixed_script(token) else token
    if is_media_allowlisted(out):
        return out
    prefix, body = _peel_list_marker(out)
    if body != out:
        if not is_media_allowlisted(body):
            body = _decode_obfuscation(body)
        return prefix + body
    return _decode_obfuscation(out)


def fold_at_signs(text: str) -> str:
    """
    Fold '@' -> 'A' only when it is not adjacent to whitespace.

    Keeps spaced uses like 'user @ channel' or trailing ' @', while folding
    embedded stand-ins like 'CH@T' / '@V@ILABLE'.
    """
    if not text or "@" not in text:
        return text
    out: list[str] = []
    for index, char in enumerate(text):
        if char != "@":
            out.append(char)
            continue
        prev = text[index - 1] if index > 0 else None
        nxt = text[index + 1] if index + 1 < len(text) else None
        if (prev is not None and prev.isspace()) or (
            nxt is not None and nxt.isspace()
        ):
            out.append(char)
        else:
            out.append("A")
    return "".join(out)


def prep_text(text: str) -> str:
    if text is None:
        return text
    normalized = fold_at_signs(remove_invisible_chars(nfkc_normalize(text)))
    return "".join(
        part if part.isspace() else prep_token(part)
        for part in _TOKEN_RE.findall(normalized)
    )


def prep_record(record: dict) -> dict:
    text = record.get("text", "")
    if not isinstance(text, str):
        return record
    body = text
    label = ""
    for suffix in ("\n\npirated", "\n\nbenign"):
        if text.endswith(suffix):
            body, label = text[: -len(suffix)], suffix
            break
    output = dict(record)
    output["text"] = prep_text(body) + label
    output["text_original"] = text
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NFKC + confusable + leetspeak preparation"
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--jsonl", action="store_true")
    args = parser.parse_args()

    raw = args.input.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
        rows = parsed if isinstance(parsed, list) else [parsed]
        jsonl_input = False
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        jsonl_input = True

    output_rows = [prep_record(row) if isinstance(row, dict) else row for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.jsonl or jsonl_input:
        with args.output.open("w", encoding="utf-8") as output_file:
            for row in output_rows:
                output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        args.output.write_text(
            json.dumps(output_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"wrote {len(output_rows)} records -> {args.output}")


if __name__ == "__main__":
    main()
