"""Punctuation normalization for Vietnamese and Chinese."""

from __future__ import annotations

import re

# ── Chinese (CJK) Punctuation Rules ─────────────────────────────────────────

_CJK = "一-鿿぀-ヿ＀-￯“”‘’（）《》【】、，。！？：；…—"
_CJK_RE = f"[{_CJK}]"

_HALF_TO_FULL = {",": "，", ".": "。", "!": "！", "?": "？", ":": "：", ";": "；"}


def _convert_quotes(
    text: str,
    *,
    double_open: bool = True,
    single_open: bool = True,
) -> tuple[str, bool, bool]:
    """Convert Japanese and ASCII quotes for Chinese, returning updated quote state."""
    text = text.translate(str.maketrans({"「": "“", "」": "”", "『": "‘", "』": "’"}))

    out = []
    for ch in text:
        if ch == '"':
            out.append("“" if double_open else "”")
            double_open = not double_open
        else:
            out.append(ch)
    text = "".join(out)

    out = []
    for index, ch in enumerate(text):
        if ch == "'":
            before = text[index - 1] if index else ""
            after = text[index + 1] if index + 1 < len(text) else ""
            before_letter = before.isascii() and before.isalpha()
            after_letter = after.isascii() and after.isalpha()
            if before_letter and after_letter:
                out.append("’")
            elif before_letter and not single_open:
                out.append("’")
                single_open = True
            elif before_letter:
                out.append("’")
            else:
                out.append("‘" if single_open else "’")
                single_open = not single_open
        else:
            out.append(ch)
    return "".join(out), double_open, single_open


def _convert_ellipsis_dash(text: str) -> str:
    """Normalize ellipsis and dash variants to standard double-character forms for Chinese."""
    text = re.sub(r"。{3,}", "……", text)
    text = re.sub(r"・{2,}", "……", text)
    text = re.sub(r"\.{3,}", "……", text)
    text = re.sub(r"…+", "……", text)
    text = re.sub(r"-{2,}", "——", text)
    text = re.sub(r"—{1,}", "——", text)
    return text


def _convert_halfwidth(text: str) -> str:
    """Convert half-width punctuation next to CJK to full-width."""

    def repl(m: re.Match) -> str:
        """Replace a matched half-width punctuation character."""
        return _HALF_TO_FULL[m.group(0)]

    pattern = re.compile(rf"(?<={_CJK_RE})[,.!?:;]|[,.!?:;](?={_CJK_RE})")
    return pattern.sub(
        lambda match: (
            match.group(0)
            if match.start() > 0
            and text[match.start() - 1].isascii()
            and text[match.start() - 1].isalnum()
            else repl(match)
        ),
        text,
    )


def _normalize_with_quote_state(
    text: str,
    *,
    double_open: bool,
    single_open: bool,
) -> tuple[str, bool, bool]:
    """Normalize punctuation in a Chinese segment under given quote state."""
    if not text:
        return text, double_open, single_open
    text, double_open, single_open = _convert_quotes(
        text,
        double_open=double_open,
        single_open=single_open,
    )
    text = _convert_ellipsis_dash(text)
    text = _convert_halfwidth(text)
    text = re.sub(r"([，。！？：；、])\s+", r"\1", text)
    text = re.sub(rf"([”’》】])\s+(?={_CJK_RE})", r"\1", text)
    return text, double_open, single_open


def normalize_zh(text: str) -> str:
    """Normalize punctuation for a Chinese segment."""
    normalized, _, _ = _normalize_with_quote_state(
        text,
        double_open=True,
        single_open=True,
    )
    return normalized


def normalize_zh_segments(
    texts: list[str],
    continuations: list[bool] | None = None,
) -> list[str]:
    """Normalize punctuation across segments passing quote state between continuations for Chinese."""
    if continuations is None:
        continuations = [False] * len(texts)
    if len(continuations) != len(texts):
        raise ValueError("texts and continuations must have the same length")

    normalized: list[str] = []
    double_open = True
    single_open = True
    for index, (text, continuation) in enumerate(zip(texts, continuations)):
        if index == 0 or not continuation:
            double_open = True
            single_open = True
        value, double_open, single_open = _normalize_with_quote_state(
            text,
            double_open=double_open,
            single_open=single_open,
        )
        normalized.append(value)
    return normalized


# ── Vietnamese Punctuation Rules ────────────────────────────────────────────

_CJK_PUNCT_TO_VI = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "：": ":",
        "；": ";",
        "、": ",",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "《": "“",
        "》": "”",
        "「": "“",
        "」": "”",
        "『": "‘",
        "』": "’",
        "«": "“",
        "»": "”",
    }
)

_VI_ALPHA = r"a-zA-Z\u00C0-\u1EF9"
_VI_ALNUM = r"a-zA-Z0-9\u00C0-\u1EF9"


def _convert_quotes_vi(
    text: str,
    *,
    double_open: bool = True,
    single_open: bool = True,
) -> tuple[str, bool, bool]:
    """Convert foreign and straight quotes to curved quotes for Vietnamese."""
    text = text.translate(_CJK_PUNCT_TO_VI)

    # Convert repeated ellipses and double dashes
    text = re.sub(r"。{3,}", "...", text)
    text = re.sub(r"・{2,}", "...", text)
    text = re.sub(r"…+", "...", text)
    text = re.sub(r"\.{3,}", "...", text)
    text = re.sub(r"-{2,}", "—", text)
    text = re.sub(r"—{2,}", "—", text)

    # Double quotes
    out = []
    for index, ch in enumerate(text):
        if ch == '"':
            if double_open:
                before = text[index - 1] if index else ""
                if before and re.match(rf"[{_VI_ALNUM},.!?:;]", before):
                    out.append(" “")
                else:
                    out.append("“")
                double_open = False
            else:
                after = text[index + 1] if index + 1 < len(text) else ""
                if after and re.match(rf"[{_VI_ALNUM}]", after):
                    out.append("” ")
                else:
                    out.append("”")
                double_open = True
        else:
            out.append(ch)
    text = "".join(out)

    # Single quotes / apostrophes
    out = []
    for index, ch in enumerate(text):
        if ch == "'":
            before = text[index - 1] if index else ""
            after = text[index + 1] if index + 1 < len(text) else ""
            before_letter = bool(re.match(rf"[{_VI_ALPHA}]", before))
            after_letter = bool(re.match(rf"[{_VI_ALPHA}]", after))
            if before_letter and after_letter and single_open:
                # In-word apostrophe (e.g. It's, John's, d'Artagnan, O'Neill)
                out.append("’")
            elif single_open:
                # Opening single quote
                if before and re.match(rf"[{_VI_ALNUM},.!?:;]", before):
                    out.append(" ‘")
                else:
                    out.append("‘")
                single_open = False
            else:
                # Closing single quote
                if after and re.match(rf"[{_VI_ALNUM}]", after):
                    out.append("’ ")
                else:
                    out.append("’")
                single_open = True
        else:
            out.append(ch)
    return "".join(out), double_open, single_open


def _fix_vietnamese_spacing(text: str) -> str:
    """Normalize spacing before and after punctuation in Vietnamese text."""
    # Remove space before punctuation: , . ! ? : ; ) ] } ” ’ %
    text = re.sub(r"[^\S\r\n]+([,.!?:;\)\]\}”’%])", r"\1", text)
    # Remove space before ellipsis
    text = re.sub(r"[^\S\r\n]+(\.\.\.)", r"\1", text)

    # Remove space after opening brackets / quotes: ( [ { “ ‘
    text = re.sub(r"([\(\[\{“‘])[^\S\r\n]+", r"\1", text)

    # Add space before opening brackets / quotes if preceded by word or closing punctuation
    text = re.sub(rf"([{_VI_ALNUM},.!?:;])([“‘\(\[\{{])", r"\1 \2", text)

    # Add space after closing double quotes / brackets if followed by word/opening quote
    text = re.sub(rf"([”\)\]}}])([{_VI_ALNUM}“‘\(\[\{{])", r"\1 \2", text)

    # Add space after closing single quote if preceded by quote/bracket or non-letter
    text = re.sub(rf"([’])(?=[{_VI_ALPHA}]{{2,}})(?<![{_VI_ALPHA}]’)", r"\1 ", text)
    text = re.sub(rf"(‘[^{{}}‘’]*’)([{_VI_ALNUM}])", r"\1 \2", text)

    # Add space after comma and semicolon if followed by letter or quote/bracket
    text = re.sub(rf"([,;])([{_VI_ALPHA}“‘\(\[\{{])", r"\1 \2", text)

    # Add space after ! and ? if followed by letter/digit/quote/bracket
    text = re.sub(rf"([!?])([{_VI_ALNUM}“‘\(\[\{{])", r"\1 \2", text)

    # Add space after colon if followed by letter or quote/bracket (preserves 10:30 time)
    text = re.sub(rf"(:)([{_VI_ALPHA}“‘\(\[\{{])", r"\1 \2", text)

    # Add space after period if followed by word, preserving numbers (3.14) and acronyms (TP.HCM)
    def period_repl(m: re.Match) -> str:
        full = m.group(0)
        before_word = m.group(1)
        after_word = m.group(2)
        if before_word.isdigit() and after_word.isdigit():
            return full
        if (
            len(before_word) <= 2
            and before_word.isupper()
            and len(after_word) <= 3
            and after_word.isupper()
        ):
            return full
        return f"{before_word}. {after_word}"

    text = re.sub(rf"([{_VI_ALNUM}]+)\.([{_VI_ALNUM}]+)", period_repl, text)

    # Add space after period if followed by quote or bracket
    text = re.sub(r"(\.)([“‘\(\[\{])", r"\1 \2", text)

    # Collapse multiple horizontal spaces to single space and trim lines
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        cleaned = re.sub(r"[^\S\r\n]+", " ", line).strip()
        cleaned_lines.append(cleaned)
    return "\n".join(cleaned_lines)


def _normalize_vi_with_quote_state(
    text: str,
    *,
    double_open: bool,
    single_open: bool,
) -> tuple[str, bool, bool]:
    """Normalize punctuation in a Vietnamese segment under given quote state."""
    if not text:
        return text, double_open, single_open
    converted, double_open, single_open = _convert_quotes_vi(
        text,
        double_open=double_open,
        single_open=single_open,
    )
    normalized = _fix_vietnamese_spacing(converted)
    return normalized, double_open, single_open


def normalize_vi(text: str) -> str:
    """Normalize punctuation and spacing for a Vietnamese segment."""
    normalized, _, _ = _normalize_vi_with_quote_state(
        text,
        double_open=True,
        single_open=True,
    )
    return normalized


def normalize_vi_segments(
    texts: list[str],
    continuations: list[bool] | None = None,
) -> list[str]:
    """Normalize punctuation across segments passing quote state between continuations for Vietnamese."""
    if continuations is None:
        continuations = [False] * len(texts)
    if len(continuations) != len(texts):
        raise ValueError("texts and continuations must have the same length")

    normalized: list[str] = []
    double_open = True
    single_open = True
    for index, (text, continuation) in enumerate(zip(texts, continuations)):
        if index == 0 or not continuation:
            double_open = True
            single_open = True
        value, double_open, single_open = _normalize_vi_with_quote_state(
            text,
            double_open=double_open,
            single_open=single_open,
        )
        normalized.append(value)
    return normalized


# ── Target Language Dispatcher ──────────────────────────────────────────────


def normalize_text(text: str, target_lang: str) -> str:
    """Normalize punctuation in a single text string according to target language."""
    lang = (target_lang or "").lower().replace("_", "-")
    if lang == "vi" or lang.startswith("vi-"):
        return normalize_vi(text)
    if lang == "zh" or lang.startswith("zh-"):
        return normalize_zh(text)
    return text


def normalize_segments(
    texts: list[str],
    target_lang: str,
    continuations: list[bool] | None = None,
) -> list[str]:
    """Normalize punctuation across segments according to target language."""
    lang = (target_lang or "").lower().replace("_", "-")
    if lang == "vi" or lang.startswith("vi-"):
        return normalize_vi_segments(texts, continuations)
    if lang == "zh" or lang.startswith("zh-"):
        return normalize_zh_segments(texts, continuations)
    return texts
