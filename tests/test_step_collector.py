"""vLLM 단계별 수집기. 실제 로더와 인터페이스를 쓰지만 로짓은 가짜이고 엔진은 띄우지 않는다."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")
from helpers import step_metrics  # noqa: E402
from vllm.exceptions import VLLMValidationError  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.worker.gpu.sample.logits_processor import (  # noqa: E402
    build_custom_logits_processors,
    build_custom_logits_processors_params_validator,
)

from experiments.engine import PROCESSORS  # noqa: E402
from experiments.step_collector import TOP  # noqa: E402
from experiments.step_log import read_steps  # noqa: E402
from tests.test_vllm_processor import MODEL, VOCAB, context, request_state  # noqa: E402

PROMPT = 3  # 프롬프트 길이


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """엔진에 등록하는 순서 그대로 [수집기, 차단기]를 만든다."""
    monkeypatch.setenv("STEP_LOG_DIR", str(tmp_path))
    state = request_state()
    state.prompt_len = SimpleNamespace(gpu=torch.full((4,), PROMPT))
    config = SimpleNamespace(model_config=SimpleNamespace(
        tokenizer=MODEL, model=MODEL, runner_type="generate", tokenizer_mode="auto", tokenizer_revision=None,
        trust_remote_code=False, skip_tokenizer_init=False, hf_config=None, max_model_len=32,
    ))
    processors = build_custom_logits_processors(config, state, False, PROCESSORS)

    def add(slot, **params):
        needed = [p.add_request(slot, SamplingParams(**params)) for p in processors]
        for p in processors:
            p.apply_staged_writes()
        return needed

    def run(logits, slots, step, input_ids=None):
        ctx = context(slots, input_ids or [10] * len(slots), [PROMPT + step - 1] * len(slots))
        for p in processors:
            logits = p.apply(logits, ctx)
        return logits

    return SimpleNamespace(add=add, run=run, collector=processors[0], mask=processors[0].blocker.mask, dir=tmp_path)


def test_records_match_reference_and_do_not_change_logits(pipeline):
    assert pipeline.add(2, extra_args={"collect": "a"}) == [True, False]
    pipeline.add(0)
    blocked = pipeline.mask.blocked[0]
    saved = []
    for step in range(3):
        logits = torch.randn(2, VOCAB) * 3
        saved.append(logits[1].clone())
        out = pipeline.run(logits.clone(), [0, 2], step)
        assert torch.equal(out, logits)
    pipeline.collector.flush()
    steps, missing = read_steps(pipeline.dir, {"a": 3})
    assert not missing
    for i, z in enumerate(saved):
        m = step_metrics(z, blocked, TOP)
        assert steps["a"]["mass"][i] == pytest.approx(m["mass"], abs=1e-12)
        assert steps["a"]["kl"][i] == pytest.approx(m["kl_identity"], abs=1e-9)
        assert steps["a"]["top_id"][i].tolist() == [r[0] for r in m["before"]]
        assert steps["a"]["top_blocked"][i].tolist() == [r[3] for r in m["before"]]
        assert steps["a"]["allowed_id"][i].tolist() == [r[0] for r in m["after"]]
        q = steps["a"]["allowed_p"][i] / (1 - m["mass"])
        assert q == pytest.approx([r[2] for r in m["after"]], rel=1e-5)
        assert steps["a"]["margin"][i] == pytest.approx((z[blocked].max() - z[~blocked].max()).item(), abs=1e-5)


def test_records_raw_logits_even_when_blocking(pipeline):
    assert pipeline.add(1, extra_args={"collect": "b", "block_foreign": True}) == [True, True]
    logits = torch.zeros(1, VOCAB)
    out = pipeline.run(logits.clone(), [1], 0)
    assert torch.isinf(out[0]).sum() == pipeline.mask.blocked[0].sum()
    pipeline.collector.flush()
    steps, _ = read_steps(pipeline.dir, {"b": 1})
    assert steps["b"]["mass"][0] == pytest.approx(pipeline.mask.blocked[0].double().mean().item())


def test_force_replays_the_answer(pipeline):
    answer = [500, 104, 7]
    pipeline.add(3, temperature=0, max_tokens=3, ignore_eos=True, extra_args={"collect": "c", "force": answer})
    pipeline.add(1, extra_args={"collect": "d"})
    for step, token in enumerate(answer):
        logits = torch.randn(2, VOCAB)
        out = pipeline.run(logits.clone(), [1, 3], step)
        assert out[1].argmax() == token and torch.isfinite(out[1]).sum() == 1
        assert torch.equal(out[0], logits[0])
    pipeline.collector.flush()
    steps, missing = read_steps(pipeline.dir, {"c": 3, "d": 3})
    assert not missing and 0 < steps["c"]["mass"].min()


def test_recycled_slot_forgets_force_and_key(pipeline):
    pipeline.add(1, temperature=0, max_tokens=1, ignore_eos=True, extra_args={"collect": "old", "force": [5]})
    pipeline.add(1)
    logits = torch.randn(1, VOCAB)
    assert torch.equal(pipeline.run(logits.clone(), [1], 0), logits)
    pipeline.add(1, extra_args={"collect": "new"})
    assert torch.equal(pipeline.run(logits.clone(), [1], 0), logits)
    pipeline.collector.flush()
    assert read_steps(pipeline.dir, {"old": 1, "new": 1})[1] == ["old"]


def test_slot_reuse_before_flush_keeps_keys_apart(pipeline):
    for key in ("x", "y"):
        pipeline.add(1, extra_args={"collect": key})
        pipeline.run(torch.randn(1, VOCAB), [1], 0)
    pipeline.collector.flush()
    steps, missing = read_steps(pipeline.dir, {"x": 1, "y": 1})
    assert not missing and steps["x"]["mass"][0] != steps["y"]["mass"][0]


def test_flush_request_writes_everything(pipeline):
    pipeline.add(0, extra_args={"collect": "e"})
    pipeline.run(torch.randn(1, VOCAB), [0], 0)
    assert not list(pipeline.dir.iterdir())
    assert pipeline.add(1, extra_args={"collect_flush": True})[0] is True
    pipeline.run(torch.randn(1, VOCAB), [1], 0)
    assert [p.suffix for p in pipeline.dir.iterdir()] == [".npz"]
    assert not read_steps(pipeline.dir, {"e": 1})[1]


def test_reader_trims_overrun_uses_last_and_reports_gaps(tmp_path):
    import os

    def write(name, when, keys, steps, mass):
        np.savez(tmp_path / f"steps-{name}.npz", key=np.array(keys), step=np.array(steps), mass=np.array(mass))
        os.utime(tmp_path / f"steps-{name}.npz", (when, when))

    write("z", 1, ["a", "a", "a", "b"], [0, 1, 2, 1], [0.1, 0.2, 0.9, 0.5])
    write("a", 2, ["a"], [1], [0.3])
    (tmp_path / "steps-cut.tmp").write_bytes(b"broken")
    steps, missing = read_steps(tmp_path, {"a": 2, "b": 2})
    assert steps["a"]["mass"].tolist() == [0.1, 0.3]
    assert missing == ["b"]


def test_state_dependent_mask_uses_history(pipeline, qwen):
    """E3 다음의 81 은 히라가나만 완성하므로 외국어로 센다."""
    vocab = qwen[0].get_vocab()
    pipeline.add(0, extra_args={"collect": "f"})
    logits = torch.full((1, VOCAB), -50.0)
    logits[0, vocab["ģ"]] = 0.0
    pipeline.run(logits.clone(), [0], 0, [vocab["ã"]])
    pipeline.run(logits.clone(), [0], 1, [10])
    pipeline.collector.flush()
    mass = read_steps(pipeline.dir, {"f": 2})[0]["f"]["mass"]
    assert mass[0] > 0.99 and mass[1] < 0.01


@pytest.mark.parametrize("params", [
    {"extra_args": {"force": [1]}},
    {"extra_args": {"collect": ""}},
    {"extra_args": {"collect": "a"}, "presence_penalty": 1.5},
    {"extra_args": {"collect": "a"}, "repetition_penalty": 1.05},
    {"extra_args": {"collect": "a"}, "logit_bias": {1: 1.0}},
    {"extra_args": {"collect": "a", "force": []}},
    {"extra_args": {"collect": "a", "force": [1, 2]}, "max_tokens": 3, "ignore_eos": True},
    {"extra_args": {"collect": "a", "force": [1, 2]}, "max_tokens": 2},
])
def test_invalid_requests_are_rejected(params):
    validate = build_custom_logits_processors_params_validator(tuple(PROCESSORS))
    with pytest.raises(VLLMValidationError):
        validate(SamplingParams(**params))


def test_valid_requests_are_accepted():
    validate = build_custom_logits_processors_params_validator(tuple(PROCESSORS))
    validate(SamplingParams())
    validate(SamplingParams(presence_penalty=1.5))
    validate(SamplingParams(extra_args={"collect": "a", "force": [1, 2]}, max_tokens=2, ignore_eos=True))
