"""2차 실험: 외국어 확률이 높은 지점에서 갈라 생성해 차단이 정답률을 바꾸는지 잰다.

python experiments/second_run.py --pack second-tasks.jsonl --first first-tasks.jsonl runs/first/pairs.jsonl   GPU 없이 문항을 고른다
python experiments/second_run.py --out runs/second --tasks second-tasks.jsonl                                끝난 답은 건너뛰고 계속한다

env, small, reference  첫 실행과 같다. 작은 모델로 차단, 수집기, 기준값을 확인한다
batch                  작은 모델로 여러 요청을 함께 처리할 때 요청별 기록이 하나씩 처리한 값과 같은지 본다
screen                 차단 없이 풀어 외국어 확률 합 m 이 큰 지점을 찾는다
branch                 고른 지점의 앞부분을 고정하고 차단한 답과 차단하지 않은 답을 같은 횟수로 생성한다

규칙은 docs/experiments.md 03절에 있다. 결과를 보기 전에 정했다.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import checks as C  # noqa: E402
from experiments import engine as E  # noqa: E402
from experiments import first_run as F  # noqa: E402
from experiments.graders import grade  # noqa: E402
from experiments.leaks import check, token_flags  # noqa: E402
from experiments.measure import foreign_chars  # noqa: E402
from experiments.store import Store  # noqa: E402

STEPS = ["env", "small", "reference", "batch", "main"]
PER_SUBJECT, HANJA_SUBJECT, HRM8K = 40, 100, 240
HANJA = ("Korean-History", "Law", "Criminal-Law", "Taxation", "Patent", "Real-Estate", "Political-Science-and-Sociology", "Education")
MAX_TOKENS, MAX_PROMPT = 1024, 3000
SEQS = 48
HIGH, LOW = 0.1, 0.05
HIGH_POINTS, LOW_POINTS, ROUNDS = 160, 80, 16
MIN_REST = 100  # 지점 뒤에 이만큼은 생성할 수 있어야 한다
ARMS = {"free": False, "blocked": True}
STOP_MARGIN = 60
OUTSIDE_LIMIT = 0.001  # 뽑힌 토큰이 기록한 상위 20개 밖에 있는 비율. 동률 때문에 드물게 생긴다


# ---------------------------------------------------------------------------
# 문항
# ---------------------------------------------------------------------------


def interleave(groups):
    """묶음마다 비율을 지키며 섞는다. 어디서 멈춰도 과목이 고르게 남는다."""
    order = [((i + 0.5) / len(g), n, r) for n, g in enumerate(groups) for i, r in enumerate(g)]
    return [r for _, _, r in sorted(order, key=lambda x: x[:2])]


def pack(out, first_tasks, first_pairs):
    from datasets import load_dataset

    from experiments import tasks as T

    lines = lambda p: list(map(json.loads, Path(p).read_text().splitlines()))  # noqa: E731
    known = {r["key"]: r for r in lines(first_tasks)}
    again = [known[r["item"]] for r in lines(first_pairs)[1:] if r["kind"] == "base" and r["task"] in F.TASKS and r["max_mass"] >= HIGH]
    seen, groups = {r["prompt"] for r in again}, []
    for subject in json.loads((E.HERE / "kmmlu_subjects.json").read_text()):
        rows = [T.kmmlu(dict(r), f"{subject}-{i:04d}") for i, r in enumerate(load_dataset("HAERAE-HUB/KMMLU", subject, split="test", revision=T.REVISIONS["HAERAE-HUB/KMMLU"]))]
        rows = [r for r in {r["prompt"]: r for r in rows}.values() if r["prompt"] not in seen]
        groups.append(random.Random(1).sample(rows, min(len(rows), HANJA_SUBJECT if subject in HANJA else PER_SUBJECT)))
    rows = [T.hrm8k(dict(r), f"hrm8k2-{i:04d}") for i, r in enumerate(load_dataset("HAERAE-HUB/HRM8K", "GSM8K", split="test", revision=T.REVISIONS["HAERAE-HUB/HRM8K"]))]
    groups.append(random.Random(1).sample([r for r in rows if r["prompt"] not in seen], HRM8K))
    items = again + interleave(groups)
    Path(out).write_text("".join(json.dumps({**r, "max_tokens": MAX_TOKENS}, ensure_ascii=False) + "\n" for r in items))
    print(len(items), "문항, 지난 실행에서", len(again))


# ---------------------------------------------------------------------------
# 단계별 기록
# ---------------------------------------------------------------------------


class Reader:
    """수집기가 쓰는 파일을 생기는 대로 읽어 답별로 모은다."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.seen = set(self.directory.glob("steps-*.npz"))  # 지난 실행의 파일은 쓰지 않는다
        self.parts = {}

    def poll(self):
        new = sorted(set(self.directory.glob("steps-*.npz")) - self.seen, key=lambda p: (p.stat().st_mtime_ns, p.name))
        for path in new:
            self.seen.add(path)
            with np.load(path) as data:
                columns = {c: data[c] for c in data.files}
            keys, index = np.unique(columns.pop("key"), return_inverse=True)
            for i, key in enumerate(keys.tolist()):
                rows = np.flatnonzero(index == i)
                self.parts.setdefault(key, []).append({c: v[rows] for c, v in columns.items()})
        return bool(new)

    def take(self, key, length):
        """답의 모든 단계가 모였으면 순서대로 돌려준다. 같은 단계가 두 번 있으면 나중 값을 쓴다."""
        parts = self.parts.get(key)
        if not parts:
            return None
        steps = np.concatenate([p["step"] for p in parts])
        last = np.full(length, -1)
        ok = np.flatnonzero((steps >= 0) & (steps < length))
        last[steps[ok]] = ok
        if (last < 0).any():
            return None
        del self.parts[key]
        return {c: np.concatenate([p[c] for p in parts])[last] for c in parts[0]}


def write_trace(out, batch):
    """단계별 요약. 모든 단계의 m, KL, 마진, 외국어가 뽑힐 확률과 상위 5개, m 이 0.01 이상인 단계는 상위 20개를 남긴다."""
    name = Path(out) / f"trace-{time.time_ns()}"
    join = lambda c: np.concatenate([v[c] for _, v in batch])  # noqa: E731
    mass = join("mass")
    hot = np.flatnonzero(mass >= 0.01)
    columns = {"keys": np.array([k for k, _ in batch]), "lengths": np.array([len(v["mass"]) for _, v in batch]), "hot": hot}
    columns |= {c: join(c).astype("f4") for c in ("mass", "kl", "margin", "share")}
    for c in ("top_id", "top_p", "top_blocked", "allowed_id", "allowed_p"):
        whole = join(c)
        columns[f"hot_{c}"] = whole[hot]
        if c.startswith("top"):
            columns[c] = whole[:, :5]
    with open(f"{name}.tmp", "wb") as f:
        np.savez_compressed(f, **columns)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f"{name}.tmp", f"{name}.npz")


def serve(llm, requests, out, steps, setting, finish, stop=lambda: False, end=lambda: E.remaining() - STOP_MARGIN):
    """요청을 SEQS 개씩 함께 처리한다. 답과 단계별 기록이 모두 모이면 finish(키, 답, 값)를 부른다.

    stop 이 참이면 새 요청을 넣지 않고 남은 답을 끝낸다. end 가 0 이하이면 하던 답을 버리고 멈춘다. 모두 끝났으면 True.
    """
    engine, reader, queue = llm.llm_engine, Reader(steps), list(requests)[::-1]
    waiting, pending, tokens, start, shown = {}, {}, 0, time.time(), time.time()
    total, turn = len(queue), 0

    def collect():
        reader.poll()
        batch = [(k, v) for k in list(pending) if (v := reader.take(k, len(pending[k].token_ids))) is not None]
        for _, v in batch:
            v["share"] = F.foreign_share(v["top_p"], v["top_blocked"], setting["temperature"], setting["top_k"], setting["top_p"])
        if batch:
            write_trace(out, batch)
        for k, v in batch:
            finish(k, pending.pop(k), v)

    while queue or waiting:
        if end() <= 0:
            engine.abort_request(sorted(waiting))
            waiting.clear()
            break
        if stop():
            queue.clear()
        while queue and len(waiting) < 2 * SEQS:
            key, ids, params = queue.pop()
            engine.add_request(key, {"prompt_token_ids": ids}, params)
            waiting[key] = True
        for o in engine.step() if waiting else ():
            if o.finished and waiting.pop(o.request_id, None):
                pending[o.request_id] = o.outputs[0]
                tokens += len(o.outputs[0].token_ids)
        turn += 1
        if turn % 64 == 0:
            collect()
        if time.time() - shown > 60:
            shown = time.time()
            done = total - len(queue) - len(waiting)
            print(f"{time.strftime('%T')} 답 {done}/{total} 초당 {tokens / (shown - start):.0f}토큰", flush=True)
    finished = not queue and end() > 0
    E.flush_steps(engine)
    collect()
    if pending:
        raise AssertionError(f"수집기: 단계가 빠진 답 {sorted(pending)[:5]}")
    return finished


def outside(tokens, values, blocked):
    """뽑힌 토큰이 그 단계의 상위 후보에 없는 단계 수. 기록이 다른 요청과 섞이면 크게 늘어난다."""
    ids = values["allowed_id" if blocked else "top_id"]
    return int((ids != np.asarray(tokens)[:, None]).all(1).sum())


# ---------------------------------------------------------------------------
# 갈라 생성할 지점
# ---------------------------------------------------------------------------


def answered_at(item, ids, decode):
    """앞에서부터 몇 토큰을 읽으면 정답 표기가 나오는가. 없으면 답의 길이."""
    if not grade(item, decode(ids))["parsed"]:
        return len(ids)
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if grade(item, decode(ids[:mid]))["parsed"]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def usable(item, ids, foreign, decode):
    """앞부분에 외국어도 정답 표기도 없는 단계의 수. 처음 외국어를 낸 단계까지는 들어간다."""
    return min(len(ids), answered_at(item, ids, decode), foreign[0] + 1 if foreign else len(ids), MAX_TOKENS - MIN_REST)


def locate(step, ids, mask):
    """여러 토큰으로 나뉜 글자의 중간이면 글자가 시작하는 곳까지 되돌린다."""
    before = C.states(mask, ids[: step + 1])
    while before[step]:
        step -= 1
    return step


def choose_points(rows, items):
    """선별 순서대로 m 이 큰 문항을 고르고, 두 개마다 대조 문항을 하나 고른다.

    대조는 답 전체에서 m 이 LOW 보다 작고 외국어가 뽑힐 수 없었던 문항이다. 같은 과목을 먼저, 없으면 같은 과제에서 고르고, 짝과 같은 위치에서 가른다.
    """
    order = {k: i for i, k in enumerate(items)}
    rows = sorted(rows, key=lambda r: order[r["item"]])
    high = [r for r in rows if r["point"] and r["point"]["mass"] >= HIGH][:HIGH_POINTS]
    calm = [r for r in rows if r["max_mass"] < LOW and not r["risky"]]
    points, used = [{"item": r["item"], "group": "high", **r["point"]} for r in high], set()
    pairs = random.Random(0).sample(high, min(LOW_POINTS, len(high) // 2))
    for r in pairs:
        step, item = r["point"]["start"], items[r["item"]]
        fits = [c for c in calm if c["item"] not in used and items[c["item"]]["task"] == item["task"] and c["usable"] > step and not c["states"][step]]
        fits.sort(key=lambda c: (items[c["item"]].get("subject") != item.get("subject"), order[c["item"]]))
        if fits:
            c = fits[0]
            used.add(c["item"])
            points.append({"item": c["item"], "group": "low", "step": step, "start": step, "mass": c["masses"][step], "margin": None, "share": 0.0, "pair": r["item"]})
    return points


# ---------------------------------------------------------------------------
# 27B
# ---------------------------------------------------------------------------


def run_screen(llm, mask, items, setting, store, out, steps, stop_at):
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)  # noqa: E731
    lost = [0, 0]

    def finish(key, answer, values):
        item, ids = items[key], list(answer.token_ids)
        foreign = token_flags(mask, ids)
        lost[0] += outside(ids, values, False)
        lost[1] += len(ids)
        n, before = usable(item, ids, foreign, decode), C.states(mask, ids)
        step = int(values["mass"][:n].argmax()) if n else None
        point = n and {"step": step, "start": locate(step, ids, mask), "mass": float(values["mass"][step]), "margin": float(values["margin"][step]), "share": float(values["share"][step])}
        store.add({"key": key, "item": key, "task": item["task"], "kind": "base", "text": answer.text, "ids": ids, "finish_reason": answer.finish_reason,
                   "foreign_tokens": foreign, "found": check(answer.text, item["prompt"]), **F.describe(values, setting), "usable": n, "point": point or None,
                   "states": [int(bool(s)) for s in before], "masses": [float(f"{m:.3g}") for m in values["mass"]]})

    def enough():
        return time.time() > stop_at or sum(bool(r["point"]) and r["point"]["mass"] >= HIGH for r in store.rows) >= HIGH_POINTS

    requests = []
    for key, item in items.items():
        ids = list(E.chat_ids(tokenizer, item["prompt"]))
        if key not in store.done and len(ids) <= MAX_PROMPT:
            requests.append((key, ids, SamplingParams(seed=0, max_tokens=MAX_TOKENS, extra_args={"collect": key, "block_foreign": False}, **setting)))
    finished = enough() or serve(llm, requests, out, steps, setting, finish, stop=enough)
    if lost[1] and lost[0] / lost[1] > OUTSIDE_LIMIT:
        raise AssertionError(f"상위 후보에 없는 토큰이 많습니다: {lost}")
    print("선별 끝", len(store.rows), "답, 상위 후보에 없는 토큰", lost, flush=True)
    return finished


def run_branches(llm, mask, points, rows, items, setting, store, out, steps):
    """모든 지점을 한 바퀴씩 돈다. 한 바퀴는 지점마다 차단한 답 하나와 차단하지 않은 답 하나다."""
    from vllm import SamplingParams

    tokenizer, base, requests, where = llm.get_tokenizer(), {r["item"]: r["ids"] for r in rows}, [], {}
    for s in range(ROUNDS):
        for p in random.Random(s).sample(points, len(points)):
            prefix = base[p["item"]][: p["start"]]
            prompt = list(E.chat_ids(tokenizer, items[p["item"]]["prompt"]))
            for arm, blocked in ARMS.items():
                key = f"{p['item']}/{arm}/{s}"
                where[key] = (p, arm, s, prefix)
                if key not in store.done:
                    requests.append((key, prompt + prefix, SamplingParams(seed=1000 + s, max_tokens=MAX_TOKENS - len(prefix), extra_args={"collect": key, "block_foreign": blocked}, **setting)))

    def finish(key, answer, values):
        p, arm, s, prefix = where[key]
        ids = list(answer.token_ids)
        foreign = token_flags(mask, ids)
        if ARMS[arm] and (foreign or foreign_chars(answer.text)):
            raise AssertionError(f"차단했는데 외국어가 나왔습니다: {key}")
        text = tokenizer.decode(prefix + ids, skip_special_tokens=True)
        store.add({"key": key, "item": p["item"], "group": p["group"], "arm": arm, "round": s, "text": text, "ids": ids, "finish_reason": answer.finish_reason,
                   "foreign_tokens": foreign, "found": check(text, items[p["item"]]["prompt"]), "outside": outside(ids, values, ARMS[arm]),
                   "max_mass": float(values["mass"].max()), "sum_kl": float(values["kl"].sum()), "first_mass": float(values["mass"][0]), "first_share": float(values["share"][0])})

    return serve(llm, requests, out, steps, setting, finish)


def step_main(out, tasks):
    from vllm import __version__

    from blocker_torch import ForeignMask

    spec = E.models()[F.MODEL]
    items = {r["key"]: r for r in map(json.loads, Path(tasks).read_text().splitlines())}
    setting = spec["answer"]
    meta = {"model": spec["repo"], "revision": spec["revision"], "vllm": __version__, "setting": setting, "max_tokens": MAX_TOKENS, "seqs": SEQS,
            "tasks": hashlib.sha256(Path(tasks).read_bytes()).hexdigest(), "items": len(items)}
    screen, branch = Store(out / "screen.jsonl", meta), Store(out / "branch.jsonl", meta)
    llm = E.load(F.MODEL, out / "steps-main", max_num_seqs=SEQS)
    mask = ForeignMask(llm.get_tokenizer())
    print(time.strftime("%T"), "모델 적재 끝, 선별 시작", flush=True)
    chosen = out / "points.json"
    if not chosen.exists():
        run_screen(llm, mask, items, setting, screen, out, out / "steps-main", float(os.environ.get("SCREEN_END", "inf")))
        C.write_json(chosen, choose_points(screen.rows, items))
    points = json.loads(chosen.read_text())
    print(time.strftime("%T"), "지점", {g: sum(p["group"] == g for p in points) for g in ("high", "low")}, "비교 시작", flush=True)
    finished = run_branches(llm, mask, points, screen.rows, items, setting, branch, out, out / "steps-main")
    return {"finished": finished, "screened": len(screen.rows), "points": len(points), "answers": len(branch.rows), "expected": len(points) * 2 * ROUNDS}


# ---------------------------------------------------------------------------
# 함께 처리한 기록의 확인
# ---------------------------------------------------------------------------


def gaps(a, b):
    """같은 토큰을 넣은 두 기록의 단계별 차이. 로짓은 a 의 상위 10개를 1순위와의 차이로 비교한다."""
    la, lb = np.log(a["top_p"].astype(float)), np.log(b["top_p"].astype(float))
    same = a["top_id"][:, :10, None] == b["top_id"][:, None, :]
    found, at = same.any(-1), same.argmax(-1)
    value = np.take_along_axis(lb, at, 1)
    logit = np.where(found & found[:, :1], (la[:, :10] - la[:, :1]) - (value - value[:, :1]), 0)
    return {"mass": np.abs(a["mass"] - b["mass"]), "margin": np.abs(a["margin"] - b["margin"]), "logit": np.abs(logit).ravel(), "found": found.mean()}


def step_batch(out, tasks, count=96):
    """작은 모델로 답 SEQS 개를 함께 생성하며 기록하고, 같은 토큰을 하나씩 다시 넣은 기록과 비교한다. 허용 오차는 reference 와 같다."""
    from vllm import SamplingParams

    limits = {k: json.loads((out / "reference.json").read_text())[k]["limit"] for k in ("mass", "margin", "logit")}
    rows = list(map(json.loads, Path(tasks).read_text().splitlines()))[:count]
    llm, steps = E.load(C.SMALL, out / "steps-batch", max_num_seqs=SEQS), out / "steps-batch"
    tokenizer, setting, got = llm.get_tokenizer(), E.models()[F.MODEL]["answer"], {}
    prompts = {f"{r['key']}/{i % 2}": list(E.chat_ids(tokenizer, r["prompt"])) for i, r in enumerate(rows)}
    requests = [(k, p, SamplingParams(seed=0, max_tokens=60 + 7 * (i % 20), extra_args={"collect": k, "block_foreign": k.endswith("/1")}, **setting)) for i, (k, p) in enumerate(prompts.items())]
    trace = out / "batch"
    trace.mkdir(exist_ok=True)
    start = time.time()
    serve(llm, requests, trace, steps, setting, lambda k, answer, values: got.update({k: (list(answer.token_ids), values)}))
    together, again = time.time() - start, Reader(steps)
    for k, (ids, _) in got.items():
        params = SamplingParams(temperature=0, max_tokens=len(ids), ignore_eos=True, extra_args={"collect": f"{k}/one", "force": ids})
        dict(E.stream(llm.llm_engine, [(f"{k}/one", prompts[k], params)]))
    E.flush_steps(llm.llm_engine)
    again.poll()
    found = [gaps(values, again.take(f"{k}/one", len(ids))) for k, (ids, values) in got.items()]
    report = {"answers": len(got), "steps": sum(len(i) for i, _ in got.values()), "seconds": round(together, 1),
              "outside": sum(outside(ids, v, k.endswith("/1")) for k, (ids, v) in got.items()), "top10_found": float(np.mean([f["found"] for f in found]))}
    ok = len(got) == count and report["outside"] <= OUTSIDE_LIMIT * report["steps"]
    for name, limit in limits.items():
        all_gaps = np.concatenate([f[name] for f in found])
        report[name] = {"median": float(np.median(all_gaps)), "p99": float(np.quantile(all_gaps, 0.99)), "max": float(all_gaps.max()), "limit": limit}
        ok &= report[name]["p99"] <= limit
    if not ok:
        raise AssertionError(f"함께 처리한 기록이 하나씩 처리한 값과 다릅니다: {report}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--first", nargs=2, type=Path)
    parser.add_argument("--one", choices=STEPS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pack:
        return pack(args.pack, *args.first)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.one:
        run = {"env": lambda: C.step_env(out), "small": lambda: C.step_small(out), "reference": lambda: C.step_reference(out),
               "batch": lambda: step_batch(out, args.tasks), "main": lambda: step_main(out, args.tasks)}[args.one]
        result = run()
        print(args.one, json.dumps(result, ensure_ascii=False), flush=True)
        return C.write_json(out / f"{args.one}{'' if result.get('finished', True) else '.partial'}.json", result)
    for step in STEPS:
        if (out / f"{step}.json").exists() and step != "env":
            continue
        if subprocess.run([sys.executable, __file__, "--out", str(out), "--tasks", str(args.tasks), "--one", step]).returncode:
            sys.exit(f"실패한 단계: {step}. 뒤 단계는 실행하지 않았습니다")


if __name__ == "__main__":
    os.umask(0o077)
    main()
