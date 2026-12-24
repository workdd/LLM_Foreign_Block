"""transformers 경로. 가짜 로짓과 무작위 가중치의 작은 모델을 CPU 에서 돌린다."""

import pytest
import torch

from blocker_torch import DEFAULT_RANGES, blocker

pytest.importorskip("transformers")
from transformers import LogitsProcessorList, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

try:
    from transformers_logit_processed import BlockerProcessor
except ImportError as e:  # pragma: no cover
    pytest.fail(str(e))


def has_foreign(text):
    return any(s <= ord(c) <= e for c in text for s, e in DEFAULT_RANGES)


def test_only_foreign_logits_change(qwen):
    tokenizer, mask = qwen
    logits = torch.randn(2, 152064)
    before = logits.clone()
    prompt = torch.tensor([tokenizer.encode("안녕하세요 반갑습니다")[:3]] * 2)
    out = BlockerProcessor(tokenizer)(prompt, logits)
    blocked = torch.isinf(out)
    assert torch.equal(blocked[0, : mask.blocked.size(1)], mask.blocked[0])
    assert torch.equal(out[~blocked], before[~blocked])


def test_mask_is_built_before_the_first_call(qwen, monkeypatch):
    import blocker_torch

    processor = BlockerProcessor(qwen[0], vocab_size=152064)
    monkeypatch.setattr(blocker_torch, "token_bytes", lambda _: pytest.fail("첫 호출에서 다시 만들었다"))
    tensors = processor.mask.blocked, processor.mask.next_state
    processor(torch.tensor([[1, 2, 3]]), torch.zeros(1, 152064))
    assert processor.mask.blocked is tensors[0] and processor.mask.next_state is tensors[1]


def test_pending_bytes_are_read_from_input_ids(qwen):
    tokenizer, mask = qwen
    vocab = tokenizer.get_vocab()
    e3, x81 = vocab["ã"], vocab["ģ"]  # byte-level 표기의 E3, 81
    processor = BlockerProcessor(tokenizer)
    out = processor(torch.tensor([[5, 6, e3], [5, 6, 7]]), torch.zeros(2, len(tokenizer)))
    assert torch.isinf(out[0, x81]) and not torch.isinf(out[1, x81])


def test_blocker_keeps_masks_per_tokenizer(qwen, gemma):
    """예전에는 전역 마스크 하나를 모든 토크나이저가 함께 썼다."""
    for tokenizer, mask in (qwen, gemma, qwen):
        out = blocker(tokenizer, None, torch.zeros(1, len(tokenizer)))
        assert torch.equal(torch.isinf(out[0]), mask.blocked[0])


def test_blocker_accepts_one_dimensional_logits(qwen):
    """예전 vLLM V0 호출 형태: (토큰 목록, 1차원 로짓)."""
    tokenizer, mask = qwen
    out = blocker(tokenizer, [1, 2, 3], torch.zeros(len(tokenizer)))
    assert out.dim() == 1 and torch.equal(torch.isinf(out), mask.blocked[0])


def test_hard_mask_equals_kl_projection(qwen):
    """(G)I-DLE(arXiv 2503.18050) 의 재정규화 식 (7) 은 하드 마스크와 같은 분포다."""
    tokenizer, mask = qwen
    logits = torch.randn(1, len(tokenizer), dtype=torch.float64) * 4
    p = logits.softmax(-1)[0]
    blocked = mask.blocked[0]
    m = p[blocked].sum()
    gidle = torch.where(blocked, -float("inf"), p.log() - torch.log(1 - m))
    for temperature in (0.5, 1.0, 1.5):
        hard = mask.apply(logits.clone())[0]
        torch.testing.assert_close((hard / temperature).softmax(-1), (gidle / temperature).softmax(-1))
    q = mask.apply(logits.clone())[0].softmax(-1)[~blocked]
    torch.testing.assert_close((q * (q.log() - p[~blocked].log())).sum(), -torch.log1p(-m))


def test_generate_with_random_model_never_emits_foreign_text(qwen):
    """무작위 가중치 모델은 외국어를 자주 낸다. 실제 generate 경로에서 0 건이 되어야 한다."""
    tokenizer, _ = qwen
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=152064, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2
    )
    model = Qwen2ForCausalLM(config).eval()
    inputs = tokenizer(["안녕하세요"] * 8, return_tensors="pt")
    n = inputs["input_ids"].size(1)

    def run(processors):
        torch.manual_seed(1)
        out = model.generate(
            **inputs, max_new_tokens=60, do_sample=True, top_k=0, logits_processor=LogitsProcessorList(processors), pad_token_id=tokenizer.pad_token_id
        )
        return tokenizer.batch_decode(out[:, n:], skip_special_tokens=True)

    assert any(map(has_foreign, run([])))
    assert not any(map(has_foreign, run([BlockerProcessor(tokenizer, 152064)])))
