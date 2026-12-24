"""첫 실행: 문항 선택, 추출 확률, 이어 하기, 집계. 엔진과 로짓은 가짜다."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from helpers import FakeEngine, sample

from experiments import checks as C
from experiments import engine as E
from experiments import first_report as R
from experiments import first_run as F
from experiments import first_summary as S
from experiments.store import Store

SETTING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


def task_file(tmp_path, n=40):
    rows = [{"key": f"kmmlu-{i}", "task": "kmmlu", "prompt": f"문제 {i}", "answer": "A", "max_tokens": 400} for i in range(2 * n)]
    rows += [{"key": f"hrm8k-{i}", "task": "hrm8k", "prompt": f"수학 {i}", "answer": 3.0, "max_tokens": 500} for i in range(n)]
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_items_stay_balanced_when_cut_short(tmp_path):
    items = F.read_items(task_file(tmp_path))
    assert len(items) == 100 + 120 and len({r["key"] for r in items}) == 220
    half = [r["task"] for r in items[:110]]
    assert abs(half.count("leak") - 50) <= 1 and abs(half.count("kmmlu") - 40) <= 1


def test_choose_spreads_over_subjects():
    rows = [{"task": "kmmlu", "subject": i // 50} for i in range(2000)] + [{"task": "hrm8k"}] * 500 + [{"task": "ifeval_ko"}]
    picked = F.choose(rows)
    subjects = [r["subject"] for r in picked if r["task"] == "kmmlu"]
    assert len(picked) == 450 and len(subjects) == 300 and {subjects.count(s) for s in range(40)} == {7, 8}


def test_foreign_share_matches_actual_sampling():
    torch.manual_seed(0)
    logits, blocked = torch.randn(60) * 3, torch.arange(60) % 3 == 0
    p, ids = logits.double().softmax(-1).topk(20)
    share = F.foreign_share(p.numpy()[None], blocked[ids].numpy()[None], 0.7, 20, 0.8)[0]
    noise = -torch.log(-torch.log(torch.rand(40000, 60)))
    drawn = sample(logits.expand(40000, -1), torch.zeros(60), noise, temperature=0.7, top_k=20, top_p=0.8)
    assert 0.02 < share < 0.98 and share == pytest.approx(blocked[drawn].float().mean().item(), abs=0.01)
    with pytest.raises(ValueError):
        F.foreign_share(p.numpy()[None, :10], blocked[ids].numpy()[None, :10], 0.7, 20, 0.8)


def test_store_resumes_and_repairs_a_cut_line(tmp_path):
    path = tmp_path / "a.jsonl"
    store = Store(path, {"m": 1})
    store.add({"key": "x", "text": "가"})
    store.add({"key": "y"})
    with path.open("ab") as f:
        f.write('{"key": "z", "te'.encode())
    store = Store(path, {"m": 1})
    assert store.done == {"x", "y"}
    store.add({"key": "z"})
    assert [json.loads(line).get("key") for line in path.read_text().splitlines()] == [None, "x", "y", "z"]
    with pytest.raises(ValueError, match="설정이 다른"):
        Store(path, {"m": 2})


def values(n, risky=()):
    top_p, top_blocked = np.zeros((n, 20)), np.zeros((n, 20), dtype=bool)
    top_p[:, 0], top_p[:, 1] = 0.9, 0.1
    for s in risky:
        top_p[s, :2], top_blocked[s, 1] = (0.6, 0.4), True
    return {"top_p": top_p, "top_blocked": top_blocked, "top_id": np.tile(np.arange(20), (n, 1)), "mass": np.where(top_blocked[:, 1], 0.4, 1e-5),
            "margin": np.where(top_blocked[:, 1], -0.4, -9.0), "kl": np.full(n, 1e-5)}


def test_describe_lists_only_steps_that_could_leak():
    d = F.describe(values(5, risky=(1, 3)), SETTING)
    assert [r["step"] for r in d["risky"]] == [1, 3] and d["risky"][0]["token"] == 1 and d["max_mass"] == 0.4
    one = d["risky"][0]["share"]
    assert d["leak_probability"] == pytest.approx(1 - (1 - one) ** 2)
    assert F.describe(values(5), SETTING)["leak_probability"] == 0


@pytest.fixture
def world(monkeypatch, tmp_path, qwen):
    pytest.importorskip("vllm")
    tokenizer, state = qwen[0], SimpleNamespace(calls=[], leak_when_blocked=False, stop_after=None)

    def answer(key, ids, params):
        extra = params.extra_args
        if extra.get("collect_flush"):
            return [0], ""
        state.calls.append((key, params, ids))
        leaks = "kmmlu-0/" in key and not extra.get("block_foreign")
        if state.leak_when_blocked and extra.get("block_foreign"):
            leaks = True
        text = "봄은 温带 이다.\n정답: B" if leaks else "봄은 온대 이다.\n정답: A"
        out = tokenizer.encode(text)
        if "collect" in extra:
            v = values(len(out), risky=(2,) if "hrm8k-1/" in key else ())
            np.savez(tmp_path / "out/steps-main" / f"steps-{len(state.calls):05d}.npz", key=np.array([extra["collect"]] * len(out)), step=np.arange(len(out)), **v)
        return out, text

    def load(name, steps, **kwargs):
        assert kwargs == {"exact": True}
        steps.mkdir(parents=True, exist_ok=True)
        engine = FakeEngine(answer, state.stop_after)
        return SimpleNamespace(llm_engine=engine, get_tokenizer=lambda: tokenizer)

    monkeypatch.setattr(E, "load", load)
    monkeypatch.setattr(F, "LEAK_PROMPTS", 5)
    monkeypatch.setenv("NIGHT_END", "inf")
    state.tasks, state.out = task_file(tmp_path, 4), tmp_path / "out"
    return state


def test_main_pairs_resumes_and_reports(world, monkeypatch):
    world.stop_after = 20  # 홀수 번째가 답 생성, 짝수 번째가 기록 저장이다
    first = F.step_main(world.out, world.tasks)
    assert not first["finished"] and 0 < first["answers"] < 34
    world.stop_after = None
    monkeypatch.setenv("NIGHT_END", "inf")
    result = F.step_main(world.out, world.tasks)
    assert result["finished"]
    keys = [k for k, _, _ in world.calls]
    assert result["answers"] == 2 * 17 + 1
    pairs = [k for k in keys if k.count("/") == 1]
    assert len(pairs) - len(set(pairs)) <= 1  # 끊긴 요청만 다시 실행한다
    assert {p.seed for k, p, _ in world.calls if k in pairs} == {0}

    report = R.main(world.out, world.tasks)
    assert report["repeat"] == {"n": 1, "same_answer": 1, "max_mass_gap": 0.0}
    assert report["total"]["n"] == 12 and report["by_task"]["kmmlu"]["better"] == 1 and report["total"]["worse"] == 0
    assert sum(b["n"] for b in report["by_mass"]) == sum(b["n"] for b in report["by_margin"]) == sum(b["n"] for b in report["by_leak_probability"]) == 12
    assert not any(b["enough"] for b in report["by_mass"])


def test_a_leak_while_blocking_stops_the_run(world):
    world.leak_when_blocked = True
    with pytest.raises(AssertionError, match="차단했는데"):
        F.step_main(world.out, world.tasks)


def test_judge_compares_against_bf16_noise():
    full = {k: np.zeros(1000) for k in ("mass", "margin", "logit", "top1")}
    half = {**full, "margin": np.full(1000, 0.4)}
    ok, report = C.judge({**full, "margin": np.full(1000, 0.7)}, half, full)
    assert ok and report["margin"]["limit"] == pytest.approx(0.8) and report["top1_same"] == 1
    assert not C.judge({**full, "margin": np.full(1000, 0.9)}, half, full)[0]
    assert not C.judge({**full, "mass": np.full(1000, 0.02)}, half, full)[0]


def test_reference_values_match_the_collector_definition():
    torch.manual_seed(1)
    z, blocked = torch.randn(4, 50), (torch.arange(50) % 5 == 0).expand(4, -1)
    p, top = z.double().softmax(-1).topk(20)
    m = C.measure_like_vllm(z, blocked, top)
    assert torch.allclose(m["logit"], (p.log() - p.log()[:, :1])[:, :10])
    assert torch.allclose(m["margin"], (z[:, ::5].amax(-1) - z.masked_fill(blocked, -9e9).amax(-1)).double(), atol=1e-6)


def test_statistics():
    assert R.needed_pairs(0.3) == 233
    assert R.mcnemar(0, 0) == 1 and R.mcnemar(0, 6) == pytest.approx(2 / 64)
    rows = [{"before": True, "after": i >= 2, "split": 0} for i in range(10)]
    c = R.change(rows)
    assert (c["worse"], c["better"], c["enough"]) == (2, 0, False) and math.isclose(c["worse_ci"][0], 0.0567, abs_tol=1e-3)


@pytest.mark.parametrize("fails, ran", [("env", ["env"]), ("small", ["env", "small"]), ("reference", ["env", "small", "reference"]), (None, F.STEPS)])
def test_large_model_needs_every_earlier_check(monkeypatch, tmp_path, fails, ran):
    seen = []
    monkeypatch.setattr(F.subprocess, "run", lambda c, **_: seen.append(c[-1]) or SimpleNamespace(returncode=int(c[-1] == fails)))
    monkeypatch.setattr(F.sys, "argv", ["first_run.py", "--out", str(tmp_path), "--tasks", "t"])
    if fails:
        with pytest.raises(SystemExit):
            F.main()
    else:
        F.main()
    assert seen == ran


def answer(item, kind, text, ids, mass, found=()):
    return {"item": item, "task": item.split("-")[0] if item[0] != "c" else "leak", "kind": kind, "text": text, "ids": ids, "finish_reason": "stop", "found": [{"kind": k} for k in found],
            "foreign_tokens": [], "max_mass": mass, "max_margin": -1.0, "sum_kl": 0.5, "leak_probability": 0.0, "risky": []}


def test_summary_counts_unparsed_answers_apart():
    items = {"kmmlu-0": {"task": "kmmlu", "answer": "A"}, "kmmlu-1": {"task": "kmmlu", "answer": "A"}}
    rows = [answer("kmmlu-0", "base", "정답: A", [1, 2], 0.6, ["leak"]), answer("kmmlu-0", "blocked", "정답: B", [1, 3], 0.1),
            answer("kmmlu-1", "base", "풀이가 잘림", [4], 0.02), answer("kmmlu-1", "blocked", "풀이가 잘림", [4], 0.02),
            answer("cjr_topic-0", "base", "글", [5], 1.0, ["gloss"]), answer("cjr_topic-0", "blocked", "글", [6], 0.1)]
    paired = S.summarize(rows, items)
    assert [(r.get("was"), r.get("now"), r.get("scored")) for r in paired] == [("정답", "오답", True), ("답 없음", "답 없음", False), (None, None, None)]
    parts = S.tables(paired, [{"key": k, "task": k.split("-")[0]} for k in items] + [{"key": "cjr_topic-0", "task": "leak", "group": "cjr_topic"}, {"key": "cjr_topic-1", "task": "leak", "group": "cjr_topic"}])
    assert "| 중국, 일본, 러시아 주제 | 2 | 1 | 50% |" in parts["범위"]
    assert "| 중국, 일본, 러시아 주제 | 1/1 | 0/1 (0.0%, 0.0 ~ 79.3%) | 0/1 |" in parts["누출"]
    assert "| 합계 | 2 | 1/2" in parts["정확도"] and "| 합계, 채점 가능한 쌍만 | 1 | 1/1" in parts["정확도"]
    assert "| 0.5 이상 1 이하 | 1 | 1 | 1 | 1 | 0 | 1/1" in parts["질량"] and "| 0.01 이상 0.1 미만 | 1 | 0 | 0 | 0 | 0 | 0/1" in parts["질량"]


def test_summary_replaces_only_its_own_tables():
    doc = "앞\n<!-- 표: 범위 -->\n옛 표\n<!-- 표 끝 -->\n뒤"
    once = S.fill(doc, {"범위": "새 표"})
    assert "옛 표" not in once and once.startswith("앞\n") and once.endswith("\n뒤") and S.fill(once, {"범위": "새 표"}) == once
    with pytest.raises(ValueError):
        S.fill(doc, {"없는 이름": ""})
