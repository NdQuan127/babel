"""Pipeline shared language normalization utilities.

Pure functions independent of pipeline stages, shared by Runtime and PreparationService.
"""

from __future__ import annotations

# Language name / alias → ISO 639-1 two-letter code (normalizing model detection outputs)
_LANG_ALIASES = {
    "japanese": "ja",
    "日语": "ja",
    "日文": "ja",
    "jp": "ja",
    "jpn": "ja",
    "english": "en",
    "英语": "en",
    "英文": "en",
    "eng": "en",
    "russian": "ru",
    "俄语": "ru",
    "俄文": "ru",
    "rus": "ru",
    "chinese": "zh",
    "中文": "zh",
    "汉语": "zh",
    "zh-cn": "zh",
    "zho": "zh",
    "korean": "ko",
    "韩语": "ko",
    "韩文": "ko",
    "kor": "ko",
    "french": "fr",
    "法语": "fr",
    "法文": "fr",
    "german": "de",
    "德语": "de",
    "德文": "de",
    "spanish": "es",
    "西班牙语": "es",
    "西班牙文": "es",
    "italian": "it",
    "意大利语": "it",
    "意大利文": "it",
    "portuguese": "pt",
    "葡萄牙语": "pt",
    "葡萄牙文": "pt",
    "vietnamese": "vi",
    "tiếng việt": "vi",
    "tieng viet": "vi",
    "vie": "vi",
    "vi": "vi",
    "越南语": "vi",
    "越南文": "vi",
}


def normalize_lang(code: str) -> str:
    """Normalize model-returned language name or alias into ISO 639-1 two-letter code."""
    normalized = (code or "").strip().lower()
    if not normalized or normalized in {
        "auto",
        "unknown",
        "und",
        "uncertain",
        "mixed",
        "多语言",
        "未知",
    }:
        return ""
    if normalized in _LANG_ALIASES:
        return _LANG_ALIASES[normalized]
    return normalized[:2] if normalized[:2].isalpha() else ""
