"""2차 실험: 문항 섞기, 함께 처리한 기록 모으기, 갈라 생성할 지점, 이어 하기, 집계. 엔진과 로짓은 가짜다."""

import json
import os
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest

from experiments import engine as E
from experiments import second_report as R
from experiments import second_run as S
from experiments import second_summary as Y


def steps(ids, masses, blocked_token=None):
    """뽑힌 토큰이 1순위인 단계별 기록."""
    n = len(ids)
    top_id = np.tile(np.arange(900000, 900020), (n, 1))
    top_id[:, 0] = ids
    p = np.tile(np.r_[0.8, 0.2, np.full(18, 1e-9)], (n, 1)).astype("f4")
    flags = np.zeros((n, 20), dtype=bool)
    flags[:, 1] = np.asarray(masses) >= 0.1
    return {"top_id": top_id, "top_p": p, "top_blocked": flags, "allowed_id": top_id, "allowed_p": p, "mass": np.asarray(masses, dtype=float), "kl": np.full(n, 1e-3), "margin": np.full(n, -1.0)}


def test_items_stay_mixed_when_cut_short():
    rows = S.interleave([[(g, i) for i in range(n)] for g, n in (("a", 100), ("b", 40), ("c", 40))])
    half = [g for g, _ in rows[:90]]
    assert len(rows) == 180 and (half.count("a"), half.count("b"), half.count("c")) == (50, 20, 20)


def save(path, name, keys, step, **columns):
    np.savez(path / f"steps-{name}.npz", key=np.array(keys), step=np.array(step), **columns)


def test_reader_joins_interleaved_answers_and_ignores_old_files(tmp_path):
    save(tmp_path, "0", ["x"], [0], mass=np.array([9.0]))
    reader = S.Reader(tmp_path)
    save(tmp_path, "1", ["x", "y", "x"], [0, 0, 1], mass=np.array([1.0, 10.0, 2.0]))
    assert reader.poll() and reader.take("x", 3) is None
    save(tmp_path, "2", ["y", "x", "x", "x"], [1, 2, 1, 3], mass=np.array([20.0, 3.0, 2.5, 99.0]))  # 1단계가 두 번, 3단계는 답이 끝난 뒤의 기록
    assert reader.poll() and not reader.poll()
    assert reader.take("x", 3)["mass"].tolist() == [1.0, 2.5, 3.0] and reader.take("y", 2)["mass"].tolist() == [10.0, 20.0]
    assert reader.take("x", 3) is None


def test_trace_keeps_every_step_and_details_of_hot_steps(tmp_path):
    batch = [(k, {**steps([1, 2, 3], m), "share": np.zeros(3)}) for k, m in (("x", [0, 0.5, 0]), ("y", [0.02, 0, 0]))]
    S.write_trace(tmp_path, batch)
    (path,) = tmp_path.glob("trace-*")
    with np.load(path) as t:
        assert t["keys"].tolist() == ["x", "y"] and t["lengths"].tolist() == [3, 3] and t["hot"].tolist() == [1, 3]
        assert t["mass"].tolist() == pytest.approx([0, 0.5, 0, 0.02, 0, 0]) and t["top_id"].shape == (6, 5) and t["hot_top_id"].shape == (2, 20)


def test_outside_finds_records_of_another_request():
    assert S.outside([1, 2, 3], steps([1, 2, 3], [0, 0, 0]), False) == 0
    assert S.outside([1, 2, 3], steps([7, 8, 9], [0, 0, 0]), False) == 3


def test_gaps_compare_logits_by_token():
    a = steps([1, 2], [0.1, 0.2])
    b = {**a, "top_id": a["top_id"][:, ::-1], "top_p": a["top_p"][:, ::-1], "mass": a["mass"] + 0.01}
    g = S.gaps(a, b)
    assert g["logit"].max() < 1e-9 and g["found"] == 1 and g["mass"].tolist() == pytest.approx([0.01, 0.01])
    b["top_p"] = b["top_p"] * np.r_[np.ones(18), 2, 1].astype("f4")  # 2순위 확률이 두 배
    assert S.gaps(a, b)["logit"].max() == pytest.approx(np.log(2), abs=1e-6)


def test_point_stays_before_foreign_text_and_before_the_answer(qwen):
    tokenizer, mask = qwen
    item = {"task": "kmmlu", "answer": "A"}
    ids = tokenizer.encode("봄은 따뜻하다.\n정답: A 이고 끝")
    n = S.usable(item, ids, [], tokenizer.decode)
    assert tokenizer.decode(ids[:n]).endswith("A") and "A" not in tokenizer.decode(ids[: n - 1])
    assert S.usable(item, ids, [2], tokenizer.decode) == 3
    assert S.usable(item, ids[:4], [], tokenizer.decode) == 4
    split = tokenizer.encode("가 뷁")
    before = S.C.states(mask, split)
    for i in range(len(split)):
        assert not before[S.locate(i, split, mask)]


def screened(item, mass, step=5, n=20):
    return {"item": item, "point": {"step": step, "start": step, "mass": mass, "margin": 0.0, "share": 0.1}, "max_mass": mass, "risky": [1] if mass > 0.05 else [], "usable": n, "states": [0] * n, "masses": [0.01] * n}


def test_choose_points_in_order_with_matched_controls(monkeypatch):
    monkeypatch.setattr(S, "HIGH_POINTS", 4)
    items = {k: {"task": "kmmlu", "subject": k[0]} for k in ("a0", "b0", "a1", "b1", "a2", "b2", "a3", "a4")}
    items["h"] = {"task": "hrm8k"}
    rows = [screened(k, m) for k, m in (("a4", 0.9), ("a3", 0.4), ("a2", 0.5), ("a0", 0.3), ("b0", 0.2), ("a1", 0.01), ("b1", 0.01), ("h", 0.01), ("b2", 0.07))]
    points = S.choose_points(rows, items)
    assert [p["item"] for p in points if p["group"] == "high"] == ["a0", "b0", "a2", "a3"]  # 답이 끝난 순서가 아니라 문항 순서
    low = [p for p in points if p["group"] == "low"]
    assert {p["item"] for p in low} == {"a1", "b1"} and all(p["start"] == 5 for p in low)  # 다른 과제(h)와 m 이 중간인 문항(b2)은 쓰지 않는다


class Engine:
    """요청을 섞어서 처리하고 기록을 여러 답이 섞인 파일로 나눠 쓰는 가짜 엔진."""

    def __init__(self, directory, answer, stop_after=None):
        self.directory, self.answer, self.queue, self.buffer, self.turns, self.stop_after, self.peak = directory, answer, [], [], 0, stop_after, 0

    def add_request(self, key, prompt, params):
        self.queue.append((key, prompt["prompt_token_ids"], params))
        self.peak = max(self.peak, len(self.queue))

    def abort_request(self, keys):
        self.queue = [q for q in self.queue if q[0] not in keys]

    def has_unfinished_requests(self):
        return bool(self.queue)

    def step(self):
        self.turns += 1
        if self.stop_after and self.turns > self.stop_after:
            os.environ["NIGHT_END"] = "0"
        if not self.queue:
            return []
        key, ids, params = self.queue.pop(len(self.queue) // 2)
        if key == "collect-flush":
            self.write()
            return [SimpleNamespace(finished=True, request_id=key, outputs=[None])]
        out, text, masses = self.answer(key, ids, params)
        self.buffer.append((key, steps(out, masses)))
        if len(self.buffer) > 5:
            self.write()
        return [SimpleNamespace(finished=True, request_id=key, outputs=[SimpleNamespace(token_ids=out, text=text, finish_reason="stop")])]

    def write(self):
        if self.buffer:
            order = np.random.default_rng(0).permutation(sum(len(v["mass"]) for _, v in self.buffer))
            keys = np.concatenate([[k] * len(v["mass"]) for k, v in self.buffer])[order]
            step = np.concatenate([np.arange(len(v["mass"])) for _, v in self.buffer])[order]
            save(self.directory, f"{len(list(self.directory.glob('*')))}-{id(self)}", keys, step, **{c: np.concatenate([v[c] for _, v in self.buffer])[order] for c in self.buffer[0][1]})
            self.buffer = []


@pytest.fixture
def world(monkeypatch, tmp_path, qwen):
    pytest.importorskip("vllm")
    tokenizer = qwen[0]
    state = SimpleNamespace(calls=[], stop_after=None, leak_when_blocked=False, out=tmp_path / "out", tasks=tmp_path / "tasks.jsonl")

    def answer(key, ids, params):
        extra = params.extra_args
        state.calls.append((key, list(ids), params))
        if "/" not in key:  # 선별: 짝수 문항의 3단계에서 m 이 크다
            out = tokenizer.encode("봄은 온대 이다. 여름은 덥다.\n정답: A")
            return out, tokenizer.decode(out), [0.3 if int(key.split("-")[1]) % 2 == 0 and i == 3 else 0.01 for i in range(len(out))]
        if extra["block_foreign"] and not state.leak_when_blocked:
            text = " 이다.\n정답: A"
        else:
            text = " 温带 이다.\n정답: " + "AB"[int(key.split("/")[2]) % 2]
        out = tokenizer.encode(text)
        return out, tokenizer.decode(out), [0.2] + [0.01] * (len(out) - 1)

    def load(name, directory, max_num_seqs):
        directory.mkdir(parents=True, exist_ok=True)
        state.engine = Engine(directory, answer, state.stop_after)
        return SimpleNamespace(llm_engine=state.engine, get_tokenizer=lambda: tokenizer)

    state.tasks.write_text("".join(json.dumps({"key": f"kmmlu-{i}", "task": "kmmlu", "subject": "x", "prompt": f"문제 {i}", "answer": "A"}) + "\n" for i in range(20)))
    monkeypatch.setattr(E, "load", load)
    monkeypatch.setattr(S, "ROUNDS", 4)
    monkeypatch.setattr(S, "SEQS", 3)
    monkeypatch.setenv("NIGHT_END", "inf")
    return state


def test_main_screens_branches_resumes_and_reports(world, monkeypatch):
    world.stop_after = 60
    first = S.step_main(world.out, world.tasks)
    assert not first["finished"] and first["screened"] == 20 and 0 < first["answers"] < first["expected"]
    world.stop_after = None
    monkeypatch.setenv("NIGHT_END", "inf")
    result = S.step_main(world.out, world.tasks)
    assert result["finished"] and result["answers"] == result["expected"] == (10 + 5) * 2 * 4
    assert world.engine.peak <= 7
    points = json.loads((world.out / "points.json").read_text())
    assert {p["group"] for p in points} == {"high", "low"} and all(p["step"] == 3 for p in points if p["group"] == "high")
    # 같은 문항의 두 쪽은 앞부분과 시드가 같고, 바퀴마다 시드가 다르다
    calls = {k: (ids, p) for k, ids, p in world.calls}
    for p in points:
        for s in range(4):
            (a, x), (b, y) = calls[f"{p['item']}/free/{s}"], calls[f"{p['item']}/blocked/{s}"]
            assert a == b and x.seed == y.seed == 1000 + s and not x.extra_args["block_foreign"] and y.extra_args["block_foreign"]
            assert x.max_tokens == S.MAX_TOKENS - p["start"]
    report = R.main(world.out, world.tasks)
    assert report["rounds"] == 4 and report["high"]["mean"] == 0.5 and report["verdict"] == "차단이 정답률을 올림" and report["answers"]["high"]["foreign"] == 40
    keys = np.concatenate([np.load(p)["keys"] for p in world.out.glob("trace-*.npz")])
    assert len(set(keys.tolist())) == 20 + result["answers"]

    doc = world.out / "doc.md"
    doc.write_text("앞\n" + "".join(f"<!-- 표: {n} -->\n<!-- 표 끝 -->\n" for n in ("2차 선별", "2차 결과", "2차 세부", "2차 답")))
    Y.main(world.out, world.tasks, doc, world.out / "items.csv", world.out / "plot.svg")
    assert "| m 0.1 이상 | 10 | 50.0% | 100.0% | +50.0 (+50.0 ~ +50.0) |" in doc.read_text() and "| 합계 | 20 |" in doc.read_text()
    assert len((world.out / "items.csv").read_text().splitlines()) == 1 + 15 and "문제" not in (world.out / "items.csv").read_text()
    svg = ElementTree.fromstring((world.out / "plot.svg").read_text())
    assert len(svg.findall(".//{*}circle")) == 15 + 2 + 2


def test_screening_stops_by_count_not_by_result(world, monkeypatch):
    monkeypatch.setattr(S, "HIGH_POINTS", 4)
    result = S.step_main(world.out, world.tasks)
    assert result["screened"] < 20 + 1 and result["finished"]
    assert sum(p["group"] == "high" for p in json.loads((world.out / "points.json").read_text())) == 4


def test_a_leak_while_blocking_stops_the_run(world):
    world.leak_when_blocked = True
    with pytest.raises(AssertionError, match="차단했는데"):
        S.step_main(world.out, world.tasks)


def test_batch_check_compares_with_one_at_a_time(world, monkeypatch):
    world.out.mkdir()
    (world.out / "reference.json").write_text(json.dumps({k: {"limit": 0.01} for k in ("mass", "margin", "logit")}))
    shift = SimpleNamespace(by=0.0)

    def answer(key, ids, params):
        out = params.extra_args.get("force") or [1000 + int(key.split("-")[1].split("/")[0]), 5, 6]
        return out, "", [0.02 + (shift.by if key.endswith("/one") else 0)] * len(out)

    monkeypatch.setattr(E, "load", lambda name, d, max_num_seqs: (d.mkdir(parents=True, exist_ok=True), SimpleNamespace(llm_engine=Engine(d, answer), get_tokenizer=lambda: TOKENIZER))[1])
    TOKENIZER = SimpleNamespace(apply_chat_template=lambda *a, **k: {"input_ids": [1, 2]})
    assert S.step_batch(world.out, world.tasks, 20)["mass"]["p99"] == 0
    shift.by = 0.05
    with pytest.raises(AssertionError, match="다릅니다"):
        S.step_batch(world.out, world.tasks, 20)


def test_only_complete_rounds_count():
    points = [{"item": "a"}, {"item": "b"}]
    rows = [{"key": f"{i}/{a}/{s}"} for s in range(3) for i in "ab" for a in ("free", "blocked")]
    assert R.rounds_done(rows, points) == 3 and R.rounds_done(rows[:-1], points) == 2 and R.rounds_done([], points) == 0


def test_statistics_use_items_as_units():
    rng = np.random.default_rng(1)
    covered = 0
    for i in range(100):
        r = R.boot(rng.normal(0.03, 0.2, 80), seed=i)
        covered += r["ci"][0] <= 0.03 <= r["ci"][1]
    assert 88 <= covered <= 100
    assert R.boot([0.0] * 10)["p"] == 1 and R.boot([0.5] * 10)["p"] < 0.01
    for ci, text in (((-0.2, -0.1), "차단이 정답률을 떨어뜨림"), ((0.01, 0.2), "차단이 정답률을 올림"), ((-0.04, 0.04), "차이가 있어도 5%p 미만"), ((-0.06, 0.04), "결론 내리지 못함"), ((-0.04, -0.01), "차단이 정답률을 떨어뜨림, 크기는 5%p 미만")):
        assert R.verdict({"ci": ci}) == text


def test_cut_answers_count_as_wrong():
    items = {"a": {"task": "kmmlu", "answer": "A"}}
    point = [{"item": "a", "group": "high", "mass": 0.5, "share": 0.5}]
    row = lambda arm, why: {"key": f"a/{arm}/0", "item": "a", "arm": arm, "round": 0, "text": "정답: A", "finish_reason": why, "foreign_tokens": [], "found": []}  # noqa: E731
    out = R.per_item([row("free", "stop"), row("blocked", "length")], point, items, 1)[0]
    assert (out["free"], out["blocked"], out["cut"]) == (1, 0, [0, 1])
