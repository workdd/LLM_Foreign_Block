"""외국 문자 검사와 비율의 신뢰구간."""

import math
import unicodedata

FOREIGN_NAMES = (
    "CJK ", "KANGXI", "IDEOGRAPHIC ITERATION", "IDEOGRAPHIC CLOSING", "IDEOGRAPHIC NUMBER ZERO", "HANGZHOU", "BOPOMOFO",
    "VERTICAL IDEOGRAPHIC ITERATION", "HIRAGANA", "KATAKANA", "HALFWIDTH KATAKANA LETTER", "HALFWIDTH KATAKANA-HIRAGANA",
    "HALFWIDTH KATAKANA VOICED", "HALFWIDTH KATAKANA SEMI-VOICED", "COMBINING KATAKANA", "HENTAIGANA",
    "CYRILLIC", "COMBINING CYRILLIC", "MODIFIER LETTER CYRILLIC", "SLAVONIC",
)


def foreign_chars(text):
    """차단 코드와 따로 만든 검사기: 유니코드 글자 이름으로 외국어 글자를 찾는다."""
    return [c for c in text if unicodedata.name(c, "").startswith(FOREIGN_NAMES) or 0x3300 <= ord(c) <= 0x3357]


def wilson(hits, n, z=1.96):
    """비율의 95% Wilson 신뢰구간."""
    if n == 0:
        return 0.0, 1.0
    p, d = hits / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)
