"""실제 토크나이저로 토큰 분류를 확인한다."""

import unicodedata

import pytest
import torch
from conftest import load

from blocker_torch import DEFAULT_RANGES, ForeignMask, token_bytes


def walk(mask, ids):
    """토큰을 차례로 낼 때 처음 차단되는 위치. 모두 허용이면 None."""
    state = 0
    for i, token in enumerate(ids):
        if mask.blocked[state, token]:
            return i
        state = int(mask.next_state[state, token])
    return None


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


ALLOWED = {
    "korean": "안녕하세요. 오늘 서울 날씨는 맑고 기온은 23도입니다. 뷁 쀍 ㅋㅋㅋ ㅠㅠ ㄱㄴㄷ",
    "english": "The quick brown fox jumps over the lazy dog. It's naïve, isn't it? Ångström",
    "code": 'def f(x: int) -> str:\n\treturn f"{x!r}" if x >= 0 else None  # TODO\n',
    "digits": "3.141592 1,234,567원 50% 2026-12-22 １２３",
    "symbols": "「」『』《》、。·ㆍ…※→←↑↓○●◎◇◆□■△▲▽▼☆★♥♪①②③㈜㎏㎡℃±×÷≠≤≥∞∴ ₩€£¥",
    "fullwidth": "，．：；！？（）",
    "emoji": "😀😂🤣👍🏽👨‍👩‍👧‍👦🇰🇷❤️🔥🫠🪿",
    "other_scripts": "ελληνικά עברית العربية ไทย हिन्दी Tiếng Việt",
}


@pytest.mark.parametrize("name", ALLOWED)
def test_legitimate_text_is_never_blocked(tok_mask, name):
    tokenizer, mask = tok_mask
    ids = encode(tokenizer, ALLOWED[name])
    assert walk(mask, ids) is None, tokenizer.convert_ids_to_tokens(ids)


FOREIGN = ["你好", "嘿嘿", "龘", "㐂", "𠮷", "𰻞", "こんにちは", "カタカナ", "ｶﾀ", "々", "㌔", "ㄅ", "привет", "ы", "Ԁ"]


@pytest.mark.parametrize("text", FOREIGN)
def test_foreign_text_is_blocked(tok_mask, text):
    tokenizer, mask = tok_mask
    assert walk(mask, encode(tokenizer, text)) is not None


@pytest.mark.parametrize("text", ["대한민국(大韓民國)은", "print('你好')", "서울は韓国", "abc中def", "Python은 语言이다"])
def test_mixed_script_text_is_blocked(tok_mask, text):
    tokenizer, mask = tok_mask
    assert walk(mask, encode(tokenizer, text)) is not None


def test_every_character_is_classified_exactly(tok_mask):
    """할당된 모든 글자를 토큰화해, 차단 범위의 글자만 막히는지 전수 확인한다."""
    tokenizer, mask = tok_mask
    points = [
        cp
        for cp in range(0x20, 0x40000)
        if unicodedata.category(chr(cp)) not in ("Cn", "Cs", "Co")
        # 정규화로 다른 글자가 되는 토크나이저(Qwen NFC)가 있어 그런 글자는 뺀다.
        and unicodedata.normalize("NFC", chr(cp)) == chr(cp)
    ]
    special = {t for t in tokenizer.all_special_ids}
    encoded = tokenizer([chr(cp) for cp in points], add_special_tokens=False)["input_ids"]
    blocked, following = mask.blocked.tolist(), mask.next_state.tolist()
    missed, wrong = [], []
    for cp, ids in zip(points, encoded):
        if special.intersection(ids):
            continue
        state, hit = 0, False
        for token in ids:
            hit = blocked[state][token]
            if hit:
                break
            state = following[state][token]
        expected = any(s <= cp <= e for s, e in DEFAULT_RANGES)
        if hit != expected:
            (missed if expected else wrong).append(hex(cp))
    assert not missed and not wrong, (missed[:20], wrong[:20])
    assert len(points) > 100_000


def test_byte_by_byte_path_is_also_closed(tok_mask):
    """평소 토큰화와 달리 1바이트 토큰만으로 글자를 만들어도 같은 판정이 나와야 한다."""
    tokenizer, mask = tok_mask
    single = {}
    for i, b in enumerate(token_bytes(tokenizer)):
        if b and len(b) == 1 and b[0] >= 0x80:
            single.setdefault(b[0], i)
    checked = 0
    for text, foreign in [("你㐂𠮷𰻞あｶы々", True), ("가힣ㅋ㎏、，😀𝔸é€", False)]:
        for char in text:
            raw = char.encode("utf-8")
            if not all(b in single for b in raw):
                continue
            assert (walk(mask, [single[b] for b in raw]) is not None) == foreign, char
            checked += 1
    assert checked >= 15


def test_special_tokens_stay_allowed(tok_mask):
    tokenizer, mask = tok_mask
    assert not mask.blocked[:, tokenizer.all_special_ids].any()
    assert not mask.blocked[:, tokenizer.eos_token_id].any()


def test_ambiguous_lead_byte_depends_on_what_follows(qwen):
    """E3 은 'あ'(E3 81 82) 와 'ㅋ'(E3 85 8B) 의 첫 바이트다."""
    tokenizer, mask = qwen
    ids = {b: i for i, b in enumerate(token_bytes(tokenizer)) if b and len(b) == 1}
    e3 = ids[b"\xe3"]
    assert not mask.blocked[0, e3]
    state = int(mask.next_state[0, e3])
    assert mask.states[state] == b"\xe3"
    assert mask.blocked[state, ids[b"\x81"]]  # あ
    assert not mask.blocked[state, ids[b"\x85"]]  # ㅋ
    assert not mask.blocked[0, ids[b"\x81"]]  # 다른 글자의 일부로는 필요하다


def test_custom_ranges(qwen):
    tokenizer, _ = qwen
    mask = ForeignMask(tokenizer, ranges=[(0x0400, 0x052F)])
    assert walk(mask, encode(tokenizer, "你好")) is None
    assert walk(mask, encode(tokenizer, "привет")) is not None


def test_padding_ids_are_allowed(qwen):
    tokenizer, _ = qwen
    mask = ForeignMask(tokenizer, vocab_size=152064)
    assert mask.blocked.shape == (len(mask.states), 152064)
    assert not mask.blocked[:, len(tokenizer) :].any()


def test_qwen4_tiktoken_vocabulary():
    """Qwen4 는 원격 코드로 tiktoken 을 감싼 토크나이저를 쓴다. 원격 코드는 실행하지 않고
    같은 어휘 파일로 Encoding 을 만들어 Qwen3.8 (fast tokenizer) 과 같은 마스크인지 본다."""
    tiktoken = pytest.importorskip("tiktoken")
    from types import SimpleNamespace

    from huggingface_hub import hf_hub_download
    from tiktoken.load import load_tiktoken_bpe

    ranks = load_tiktoken_bpe(hf_hub_download("Qwen/Qwen4-35B-A3B", "tiktoken.model"))
    special = {"<|endoftext|>": len(ranks), "<|im_start|>": len(ranks) + 1, "<|im_end|>": len(ranks) + 2}
    encoding = tiktoken.Encoding("qwen4", pat_str=r"\S+|\s+", mergeable_ranks=ranks, special_tokens=special)
    mask = ForeignMask(SimpleNamespace(model=encoding))
    _, reference = load("Qwen/Qwen3.8-27B")
    n = len(ranks)
    assert torch.equal(mask.blocked[0, :n], reference.blocked[0, :n])
    assert not mask.blocked[:, n:].any()
    assert walk(mask, encoding.encode("龘")) is not None
    assert walk(mask, encoding.encode("안녕하세요 ㅋㅋ")) is None


def test_unsupported_tokenizer_fails_loudly():
    with pytest.raises(TypeError):
        token_bytes(object())
