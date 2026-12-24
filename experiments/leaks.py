"""외국 문자 검사기. 차단 코드의 마스크를 쓰지 않고 유니코드 글자 이름으로 답을 검사한다.

외국 문자 묶음을 세 가지로 나눈다.
- copied: 프롬프트에 그대로 있던 글자. 인용이다
- gloss: 한글 낱말 바로 뒤 괄호 안의 한자. 혈당(血糖) 처럼 한국어 글에서 정상으로 쓰는 병기다
- leak: 나머지. 누출로 센다
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.measure import foreign_chars  # noqa: E402

GLOSS = re.compile(r"(?<=[가-힣])\s?\(([^()\n]{1,20})\)")


def spans(text):
    """연속한 외국어 글자 묶음의 (시작, 끝)."""
    found, start = [], None
    for i, c in enumerate(text + " "):
        if foreign_chars(c):
            start = i if start is None else start
        elif start is not None:
            found.append((start, i))
            start = None
    return found


def check(text, prompt=""):
    """[{kind, text, start}]"""
    glosses = [m.span(1) for m in GLOSS.finditer(text)
               if all("CJK" in unicodedata.name(c, "") or c in " ,、" for c in m.group(1))]
    result = []
    for a, b in spans(text):
        piece = text[a:b]
        if piece in prompt:
            kind = "copied"
        elif any(s <= a and b <= e for s, e in glosses):
            kind = "gloss"
        else:
            kind = "leak"
        result.append({"kind": kind, "text": piece, "start": a})
    return result


def token_flags(mask, ids):
    """마스크가 막았을 토큰의 위치."""
    state, blocked = 0, []
    for i, token in enumerate(ids):
        if mask.blocked[state, token]:
            blocked.append(i)
        state = int(mask.next_state[state, token])
    return blocked


def read_prompts(path=Path(__file__).parent / "prompts/ko_leak.jsonl"):
    return {r["id"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
