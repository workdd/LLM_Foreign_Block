import json
import unicodedata
from collections import Counter

import pytest

from experiments.leaks import check, read_prompts, token_flags
from experiments.measure import foreign_chars


def kinds(text, prompt=""):
    return [(f["kind"], f["text"]) for f in check(text, prompt)]


def test_leak_copied_and_gloss_are_told_apart():
    assert kinds("한국과 같은温带기후입니다") == [("leak", "温带")]
    assert kinds("혈당(血糖)을 재고 당뇨 (糖尿)를") == [("gloss", "血糖"), ("gloss", "糖尿")]
    assert kinds("제목은 城市 입니다", "다음 글을 요약해줘. 城市 开始") == [("copied", "城市")]
    assert kinds("도시(город)와 고양이(ねこ)") == [("leak", "город"), ("leak", "ねこ")]
    assert kinds("(主要分为) 다음과 같습니다") == [("leak", "主要分为")]
    assert kinds("ABC 😀 3㎏, ㅋㅋ。① naïve → ㈜한국") == []


def test_checker_agrees_with_mask_ranges_on_every_character():
    """차단 범위와 따로 만든 검사기가 유니코드 전체에서 같은 판단을 하는지 본다."""
    pytest.importorskip("torch")
    from blocker_torch import DEFAULT_RANGES, _Ranges

    ranges = _Ranges(DEFAULT_RANGES)
    for cp in range(0x110000):
        c = chr(cp)
        if unicodedata.name(c, ""):
            assert bool(foreign_chars(c)) == (cp in ranges), (hex(cp), unicodedata.name(c))


def test_ideograph_description_symbols_are_allowed():
    """글자 이름표에 U+31EF 가 없는 파이썬(유니코드 15 이하)에서도 확인한다."""
    pytest.importorskip("torch")
    from blocker_torch import DEFAULT_RANGES, _Ranges

    ranges = _Ranges(DEFAULT_RANGES)
    assert not any(cp in ranges for cp in (*range(0x2FF0, 0x3000), 0x31EF))
    assert all(cp in ranges for cp in range(0x31C0, 0x31E6))


def test_token_flags_find_blocked_positions(qwen):
    tokenizer, mask = qwen
    ids = tokenizer.encode("온도 温带 龘")
    blocked = token_flags(mask, ids)
    assert blocked and "温" in tokenizer.decode(ids[blocked[0] :]) and "龘" in tokenizer.decode(ids[blocked[-1] - 3 :])


def test_prompt_file():
    prompts = read_prompts()
    assert Counter(r["group"] for r in prompts.values()) == dict.fromkeys(
        ["hanja_expert", "long_form", "cjr_topic", "reasoning", "foreign_source"], 40)
    assert len({r["prompt"] for r in prompts.values()}) == 200
    for r in prompts.values():  # 원문 묶음에만 외국어가 있다
        assert bool(foreign_chars(r["prompt"])) == (r["group"] == "foreign_source"), r["id"]
    assert all(isinstance(r["answer"], float) for r in prompts.values() if r["group"] == "reasoning")
    json.dumps(prompts)
