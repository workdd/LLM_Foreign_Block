"""vLLM 경로. 설치된 vLLM 의 실제 인터페이스와 로더를 쓰지만 로짓은 가짜이고 엔진은 띄우지 않는다."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")
from vllm.exceptions import VLLMValidationError  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.worker.gpu.sample.logits_processor import (  # noqa: E402
    LogitsContext,
    LogitsProcRequestState,
    build_custom_logits_processors,
    build_custom_logits_processors_params_validator,
)

from vllm_logit_processed import BlockerProcessor  # noqa: E402

MODEL = "Qwen/Qwen2.5-7B-Instruct"
VOCAB = 152064
FQCN = "vllm_logit_processed:BlockerProcessor"
ON = SamplingParams(extra_args={"block_foreign": True})
OFF = SamplingParams()


def request_state(history=None):
    tokens = torch.zeros(4, 32, dtype=torch.int32)
    for slot, ids in (history or {}).items():
        tokens[slot, : len(ids)] = torch.tensor(ids)
    return SimpleNamespace(
        device=torch.device("cpu"),
        max_num_reqs=4,
        vocab_size=VOCAB,
        all_token_ids=SimpleNamespace(gpu=tokens),
        prompt_len=None,
        prefill_len=None,
        total_len=None,
    )


def build(state=None, processors=(FQCN,)):
    """실제 엔진이 부르는 함수로 processor 를 만든다."""
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            tokenizer=MODEL, model=MODEL, runner_type="generate", tokenizer_mode="auto",
            tokenizer_revision=None, trust_remote_code=False, skip_tokenizer_init=False, hf_config=None,
        )
    )
    (processor,) = build_custom_logits_processors(config, state or request_state(), False, processors)
    return processor


def context(slots, input_ids, pos, local=None):
    slots_t = torch.tensor(slots, dtype=torch.int32)
    requests = list(dict.fromkeys(slots))
    return LogitsContext(
        expanded_idx_mapping=slots_t,
        idx_mapping=torch.tensor(requests, dtype=torch.int32),
        idx_mapping_np=np.array(requests),
        expanded_local_pos=torch.tensor(local or [0] * len(slots), dtype=torch.int32),
        input_ids=torch.tensor(input_ids),
        pos=torch.tensor(pos),
        seq_lens_upper_bound_np=np.array(pos)[: len(requests)] + 1,
    )


def admit(processor, slot, params):
    result = processor.add_request(slot, params)
    processor.apply_staged_writes()
    return result


@pytest.mark.parametrize("processors", [(FQCN,), (BlockerProcessor,)], ids=["fqcn", "class"])
def test_real_loader_builds_mask_at_startup(processors):
    processor = build(processors=processors)
    assert processor.mask.blocked.shape[1] == VOCAB
    assert processor.mask.blocked[0].sum() > 30_000


def test_only_enabled_rows_change(qwen):
    _, mask = qwen
    processor = build()
    assert admit(processor, 2, ON) is True
    assert admit(processor, 0, OFF) is False
    logits = torch.randn(2, VOCAB)
    before = logits.clone()
    out = processor.apply(logits, context([0, 2], [10, 10], [4, 4]))
    assert torch.equal(out[0], before[0])
    assert torch.equal(torch.isinf(out[1])[: mask.blocked.size(1)], mask.blocked[0])
    assert out is logits  # in-place


def test_recycled_slot_does_not_keep_old_state():
    processor = build()
    admit(processor, 1, ON)
    admit(processor, 1, OFF)
    out = processor.apply(torch.zeros(1, VOCAB), context([1], [10], [4]))
    assert not torch.isinf(out).any()


def test_batch_without_enabled_request_is_untouched(monkeypatch):
    processor = build()
    admit(processor, 0, OFF)
    monkeypatch.setattr(processor.mask, "apply", lambda *_: pytest.fail("불필요한 계산"))
    processor.apply(torch.zeros(1, VOCAB), context([0], [10], [4]))


@pytest.fixture
def pieces(qwen):
    vocab = qwen[0].get_vocab()
    return SimpleNamespace(f0=vocab["ð"], xa0=vocab["ł"], xae=vocab["®"], e3=vocab["ã"], x81=vocab["ģ"])


def test_pending_bytes_come_from_committed_tokens(pieces):
    """F0 A0 | AE ... : F0 은 확정 토큰, A0 이 이번 입력이면 Extension B 로만 완성된다."""
    processor = build(request_state({1: [5, 6, pieces.f0]}))
    admit(processor, 1, ON)
    # 직전 입력이 F0 이면 A0 을 막는다.
    out = processor.apply(torch.zeros(1, VOCAB), context([1], [pieces.f0], [2]))
    assert torch.isinf(out[0, pieces.xa0])
    # F0 다음에 9F 가 와서 이모지가 확정되면 더는 막지 않는다.
    out = processor.apply(torch.zeros(1, VOCAB), context([1], [7], [3]))
    assert not torch.isinf(out[0, pieces.xa0])


def test_three_token_history_uses_slot_and_position(qwen):
    """상태가 토큰 2개에 걸치는 경우: E3 84 까지 나오면 'ㄅ'(85) 는 막고 'ㄱ'(B1) 은 허용한다."""
    vocab = qwen[0].get_vocab()
    e3, x84, x85, xb1 = vocab["ã"], vocab["Ħ"], vocab["ħ"], vocab["±"]
    processor = build(request_state({3: [5, 6, e3], 0: [5, 6, 7]}))
    admit(processor, 3, ON)
    admit(processor, 0, ON)
    out = processor.apply(torch.zeros(2, VOCAB), context([3, 0], [x84, x84], [3, 3]))
    assert torch.isinf(out[0, x85]) and not torch.isinf(out[0, xb1])
    assert not torch.isinf(out[1, x85])


def test_speculative_rows_read_draft_tokens(pieces):
    """draft 토큰은 all_token_ids 에 아직 없고 앞 행의 input_ids 에만 있다."""
    vocab_state = request_state({1: [5, 6, 7, 0, 0]})
    processor = build(vocab_state)
    admit(processor, 1, ON)
    ctx = context([1, 1, 1], [7, pieces.e3, 9], [2, 3, 4], local=[0, 1, 2])
    out = processor.apply(torch.zeros(3, VOCAB), ctx)
    assert [bool(torch.isinf(out[r, pieces.x81])) for r in range(3)] == [False, True, False]
    history = processor._history(torch.tensor([1, 1, 1]), ctx)
    assert history.tolist() == [[5, 6, 7], [6, 7, pieces.e3], [7, pieces.e3, 9]]


def test_short_sequence_has_no_history():
    processor = build()
    assert processor._history(torch.tensor([0]), context([0], [9], [0])).tolist() == [[-1, -1, 9]]


def test_frontend_validation():
    validate = build_custom_logits_processors_params_validator((FQCN,))
    for value in (True, False, 1, 0, None):
        validate(SamplingParams(extra_args={"block_foreign": value}))
    validate(OFF)
    for value in ("yes", 2, [1]):
        with pytest.raises(VLLMValidationError, match="block_foreign"):
            validate(SamplingParams(extra_args={"block_foreign": value}))


def test_missing_tokenizer_is_reported():
    config = SimpleNamespace(model_config=SimpleNamespace(skip_tokenizer_init=True))
    with pytest.raises(ValueError, match="토크나이저"):
        BlockerProcessor(config, LogitsProcRequestState.from_request_state(request_state()))
