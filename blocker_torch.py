"""외국어(중국어, 일본어, 러시아어) 토큰 차단 마스크.

토큰을 디코딩한 글자가 아니라 바이트로 분류한다. BPE 토큰은 한 글자의 UTF-8 바이트
일부만 담을 수 있고, 이런 토큰은 디코딩하면 U+FFFD 로만 보여 어느 문자인지 알 수 없다.

- 완성된 글자 중 하나라도 차단 범위에 있으면 토큰을 차단한다.
- 끝에 남은 미완성 바이트가 차단 범위의 글자로만 완성될 수 있으면 차단한다.
- 차단 글자와 허용 글자 양쪽으로 완성될 수 있으면(예: E3 은 'あ' 도 'ㅋ' 도 된다) 허용하되,
  그 바이트를 상태로 기억해 다음 토큰이 차단 글자를 완성하는 순간에만 차단한다.
- special 토큰(EOS 등)은 차단하지 않는다.
"""

import json
from bisect import bisect_right

import torch

CHINESE_RANGES = [
    (0x2E80, 0x2FDF),  # CJK Radicals Supplement, Kangxi Radicals
    (0x3005, 0x3007),  # 々 〆 〇
    (0x3021, 0x3029),  # Hangzhou Numerals
    (0x3038, 0x303B),  # Hangzhou Numerals 10, 20, 30, 〻
    (0x3100, 0x312F),  # Bopomofo
    (0x31A0, 0x31BF),  # Bopomofo Extended
    (0x31C0, 0x31EE),  # CJK Strokes. U+31EF 는 U+2FF0~2FFF 와 같은 한자 설명용 기호라 허용
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x20000, 0x3FFFF),  # Extension B 이후 전체 (Plane 2, 3 은 한자 전용)
]
JAPANESE_RANGES = [
    (0x3040, 0x309F),  # Hiragana
    (0x30A0, 0x30FF),  # Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0x3300, 0x3357),  # 가타카나 단위 기호 (㌔ 등). ㎏, ㎡ 는 U+3380 이후라 허용
    (0xFF66, 0xFF9F),  # Halfwidth Katakana
    (0x1AFF0, 0x1B16F),  # Kana Extended-B, Supplement, Extended-A, Small Kana
]
RUSSIAN_RANGES = [
    (0x0400, 0x04FF),  # Cyrillic
    (0x0500, 0x052F),  # Cyrillic Supplement
    (0x1C80, 0x1C8F),  # Cyrillic Extended-C
    (0x2DE0, 0x2DFF),  # Cyrillic Extended-A
    (0xA640, 0xA69F),  # Cyrillic Extended-B
    (0x1D2B, 0x1D2B),  # Cyrillic Small Capital El
    (0x1D78, 0x1D78),  # Modifier Letter Cyrillic En
    (0xFE2E, 0xFE2F),  # Combining Cyrillic Titlo
    (0x1E030, 0x1E08F),  # Cyrillic Extended-D
]
DEFAULT_RANGES = CHINESE_RANGES + JAPANESE_RANGES + RUSSIAN_RANGES


def _merge(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


class _Ranges:
    def __init__(self, ranges):
        self.merged = _merge(ranges)
        self.starts = [start for start, _ in self.merged]

    def __contains__(self, cp):
        i = bisect_right(self.starts, cp) - 1
        return i >= 0 and cp <= self.merged[i][1]

    def coverage(self, lo, hi):
        """[lo, hi] 중 차단 범위의 비중: "none", "some", "all"."""
        hit = sum(max(0, min(hi, e) - max(lo, s) + 1) for s, e in self.merged)
        return "none" if hit == 0 else "all" if hit == hi - lo + 1 else "some"


# ---------------------------------------------------------------------------
# UTF-8 바이트 해석
# ---------------------------------------------------------------------------


def _char_length(lead):
    if lead < 0x80:
        return 1
    if 0xC2 <= lead <= 0xDF:
        return 2
    if 0xE0 <= lead <= 0xEF:
        return 3
    if 0xF0 <= lead <= 0xF4:
        return 4
    return 0  # 이어지는 바이트이거나 UTF-8 에 없는 바이트


def _split(data):
    """바이트를 (완성된 코드포인트 목록, 끝에 남은 미완성 바이트)로 나눈다."""
    points, i = [], 0
    while i < len(data):
        length = _char_length(data[i])
        chunk = data[i : i + length]
        if length == 0 or any(b & 0xC0 != 0x80 for b in chunk[1:]):
            i += 1  # 깨진 바이트는 U+FFFD 가 될 뿐이라 건너뛴다
            continue
        if len(chunk) < length:
            return points, bytes(chunk)
        try:
            points.append(ord(bytes(chunk).decode("utf-8")))
            i += length
        except UnicodeDecodeError:  # overlong, surrogate
            i += 1
    return points, b""


def _completions(prefix):
    """미완성 바이트가 완성될 수 있는 코드포인트 구간."""
    length = _char_length(prefix[0])
    value = prefix[0] & (0x7F >> length)
    for b in prefix[1:]:
        value = value << 6 | b & 0x3F
    shift = 6 * (length - len(prefix))
    minimum = {2: 0x80, 3: 0x800, 4: 0x10000}[length]
    return max(value << shift, minimum), min((value + 1 << shift) - 1, 0x10FFFF)


# ---------------------------------------------------------------------------
# 토큰 -> 바이트
# ---------------------------------------------------------------------------


def _byte_level_alphabet():
    """GPT-2 byte-level BPE 가 바이트를 나타내는 데 쓰는 글자표."""
    keep = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [b for b in range(256) if b not in keep]
    return {**{chr(b): b for b in keep}, **{chr(256 + i): b for i, b in enumerate(rest)}}


def _decoder_types(node):
    if isinstance(node, dict):
        yield node.get("type")
        for child in node.get("decoders", []):
            yield from _decoder_types(child)


def _tiktoken_bytes(encoding):
    special = {encoding.encode_single_token(t) for t in encoding.special_tokens_set}
    result = [None] * encoding.n_vocab
    for i in range(encoding.n_vocab):
        if i not in special:
            try:
                result[i] = encoding.decode_single_token_bytes(i)
            except KeyError:  # 비어 있는 ID
                pass
    return result


def token_bytes(tokenizer):
    """토큰 ID 순서의 바이트 목록. special 토큰과 빈 ID 는 None."""
    encoding = getattr(tokenizer, "model", None)
    if hasattr(encoding, "decode_single_token_bytes"):  # Qwen4 처럼 tiktoken 을 감싼 토크나이저
        return _tiktoken_bytes(encoding)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise TypeError(f"{type(tokenizer).__name__}: fast tokenizer 나 tiktoken 토크나이저만 지원합니다")
    decoders = set(_decoder_types(json.loads(backend.to_str())["decoder"]))
    if "ByteLevel" in decoders:
        alphabet = _byte_level_alphabet()

        def to_bytes(token):
            return bytes(alphabet[c] for c in token)

    elif "ByteFallback" in decoders:

        def to_bytes(token):
            if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
                return bytes([int(token[3:5], 16)])
            return token.replace("\u2581", " ").encode("utf-8")

    else:
        raise TypeError(f"지원하지 않는 토크나이저 디코더입니다: {sorted(map(str, decoders))}")

    vocab = tokenizer.get_vocab()
    added = tokenizer.added_tokens_decoder
    special = set(tokenizer.all_special_ids)
    result = [None] * (max(vocab.values()) + 1)
    for token, i in vocab.items():
        if i in added:  # added token 은 글자 그대로 저장된다
            if not added[i].special and i not in special:
                result[i] = added[i].content.encode("utf-8")
        elif i not in special:
            result[i] = to_bytes(token)
    return result


# ---------------------------------------------------------------------------
# 마스크
# ---------------------------------------------------------------------------


class ForeignMask:
    """모델 하나의 차단 마스크. 만들 때 어휘 전체를 한 번 분류한다.

    상태 0 은 "미완성 글자 없음"이고, 나머지 상태는 차단 여부가 아직 정해지지 않은
    미완성 바이트(E3, F0 등) 하나씩이다.

    blocked[상태, 토큰]    이 상태에서 토큰을 차단하는가
    next_state[상태, 토큰] 토큰을 낸 뒤의 상태
    """

    # UTF-8 글자의 미완성 부분은 최대 3바이트라 직전 토큰 3개만 보면 된다.
    HISTORY = 3

    def __init__(self, tokenizer, vocab_size=None, device=None, ranges=None):
        tokens = token_bytes(tokenizer)
        size = max(vocab_size or 0, len(tokens))
        self._ranges = _Ranges(DEFAULT_RANGES if ranges is None else ranges)

        # 첫 바이트가 "이어지는 바이트"인 토큰만 앞 상태에 따라 결과가 달라진다.
        dependent = [i for i, t in enumerate(tokens) if t and t[0] & 0xC0 == 0x80]
        states = {b"": 0}
        blocked_rows, next_rows = [], []
        base_blocked = base_next = None
        queue = [b""]
        while queue:
            pending = queue.pop(0)
            if base_blocked is None:
                blocked, following, targets = [False] * size, [0] * size, range(len(tokens))
            else:
                blocked, following, targets = base_blocked[:], base_next[:], dependent
            for i in targets:
                if not tokens[i]:
                    continue
                blocked[i], rest = self._classify(pending + tokens[i])
                if rest not in states:
                    states[rest] = len(states)
                    queue.append(rest)
                following[i] = states[rest]
            if base_blocked is None:
                base_blocked, base_next = blocked, following
            blocked_rows.append(blocked)
            next_rows.append(following)

        self.states = list(states)
        self.blocked = torch.tensor(blocked_rows, dtype=torch.bool, device=device)
        self.next_state = torch.tensor(next_rows, dtype=torch.uint8, device=device)

    def _classify(self, data):
        """(차단 여부, 기억할 미완성 바이트)"""
        if data.isascii():
            return False, b""
        points, rest = _split(data)
        if any(cp in self._ranges for cp in points):
            return True, b""
        coverage = self._ranges.coverage(*_completions(rest)) if rest else "none"
        return coverage == "all", rest if coverage == "some" else b""

    def fit(self, vocab_size, device):
        """마스크를 로짓과 같은 device 와 폭으로 맞춘다. 이미 맞으면 아무 일도 하지 않는다."""
        if self.blocked.device != device:
            self.blocked = self.blocked.to(device)
            self.next_state = self.next_state.to(device)
        extra = vocab_size - self.blocked.size(1)
        if extra > 0:  # 토크나이저에 없는 padding ID
            self.blocked = torch.nn.functional.pad(self.blocked, (0, extra))
            self.next_state = torch.nn.functional.pad(self.next_state, (0, extra))

    def state(self, history):
        """[행, n] 직전 토큰 ID (오래된 것부터, 없는 자리는 -1) -> [행] 상태."""
        state = torch.zeros(history.size(0), dtype=torch.long, device=history.device)
        for column in history.long().unbind(1):
            following = self.next_state[state, column.clamp(0, self.next_state.size(1) - 1)]
            state = torch.where(column >= 0, following.long(), 0)
        return state

    def apply(self, logits, history=None, rows=None):
        """차단 토큰의 로짓을 -inf 로 바꾼다(in-place).

        history: [행, n] 직전 토큰 ID. 없으면 상태 0 의 마스크를 쓴다.
        rows: [행] bool. False 인 행은 건드리지 않는다.
        """
        self.fit(logits.size(-1), logits.device)
        if history is None:
            blocked = self.blocked[:1]
        else:
            blocked = self.blocked[self.state(history)]
        blocked = blocked[:, : logits.size(-1)]
        if rows is not None:
            blocked = blocked & rows.unsqueeze(1)
        return logits.masked_fill_(blocked if logits.dim() > 1 else blocked[0], -float("inf"))


_masks = {}


def blocker(tokenizer, input_ids, logits):
    """중국어, 일본어, 러시아어 토큰을 차단하는 함수.

    마스크는 토크나이저별로 처음 한 번만 만든다. 첫 요청이 느려지지 않게 하려면
    BlockerProcessor 를 쓴다.
    """
    key = id(tokenizer)
    if key not in _masks:
        # 토크나이저를 함께 보관해 id 가 재사용되지 않게 한다.
        _masks[key] = (tokenizer, ForeignMask(tokenizer))
    history = None
    if input_ids is not None:
        history = torch.as_tensor(input_ids, device=logits.device)
        history = (history if history.dim() > 1 else history.unsqueeze(0))[:, -ForeignMask.HISTORY :]
    return _masks[key][1].apply(logits, history)
