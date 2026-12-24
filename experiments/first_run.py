"""첫 실행: 로짓과 답변 정확도의 관계를 잰다.

python experiments/first_run.py --pack first-tasks.jsonl                       GPU 없이 문항을 고른다
python experiments/first_run.py --out runs/first --tasks first-tasks.jsonl     끝난 답은 건너뛰고 계속한다

env        비어 있는 GPU 한 장인지 확인
small      0.8B 로 차단과 수집기 확인
reference  0.8B 의 vLLM 로짓을 transformers 와 비교. 여기까지 하나라도 실패하면 큰 모델을 올리지 않는다
main       27B 로 같은 프롬프트와 시드를 차단 없이, 차단하고 한 번씩 생성한다

배치 구성에 따라 로짓이 달라지지 않도록 요청을 하나씩 처리한다. 처리량은 기록만 한다.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import checks as C  # noqa: E402
from experiments import engine as E  # noqa: E402
from experiments.leaks import check, read_prompts, token_flags  # noqa: E402
from experiments.measure import foreign_chars  # noqa: E402
from experiments.step_log import read_steps  # noqa: E402
from experiments.store import Store  # noqa: E402

MODEL = "qwen3.8-27b"
STEPS = ["env", "small", "reference", "main"]
LEAK_PROMPTS = 100  # 다섯 묶음에서 20개씩
TASKS = {"kmmlu": 300, "hrm8k": 150}
SEED = 0
REPEAT_EVERY = 50  # 이 간격으로 같은 요청을 한 번 더 실행해 재현되는지 본다
STOP_MARGIN = 60


# ---------------------------------------------------------------------------
# 문항
# ---------------------------------------------------------------------------


def choose(rows):
    """과제 파일에서 문항을 고른다. KMMLU 는 과목 순서로 정렬돼 있어 같은 간격으로 뽑아 과목 비율을 지킨다."""
    picked = []
    for task, n in TASKS.items():
        same = [r for r in rows if r["task"] == task]
        picked += [same[i * len(same) // n] for i in range(n)]
    return picked


def pick(prompts, n):
    """다섯 묶음에서 같은 수씩, 앞에서부터 고른다."""
    groups = {}
    for r in prompts.values():
        groups.setdefault(r["group"], []).append(r)
    each = n // len(groups)
    return [rows[i] for i in range(each) for rows in groups.values()]


def read_items(path):
    """유출 선별 프롬프트와 과제를 섞는다. 중간에 멈춰도 종류별 비율이 유지된다."""
    leak = [{**r, "key": r["id"], "task": "leak", "max_tokens": 500} for r in pick(read_prompts(), LEAK_PROMPTS)]
    groups = [leak]
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    groups += [[r for r in rows if r["task"] == t] for t in TASKS]
    order = [((i + 0.5) / len(g), n, r) for n, g in enumerate(groups) for i, r in enumerate(g)]
    return [r for _, _, r in sorted(order, key=lambda x: x[:2])]


# ---------------------------------------------------------------------------
# 단계별 값
# ---------------------------------------------------------------------------


def foreign_share(top_p, top_blocked, temperature, top_k, nucleus):
    """[단계, 후보] 상위 후보의 원본 확률 -> 단계마다 실제 추출에서 외국어 토큰이 뽑힐 확률.

    vLLM 과 같은 순서로 temperature, top-k, top-p 를 적용한다. 후보 수가 top_k 이상이어야 정확하다.
    """
    if top_p.shape[1] < top_k:
        raise ValueError("저장한 후보가 top_k 보다 적습니다")
    p = top_p[:, :top_k].astype(float) ** (1 / temperature)
    p /= p.sum(1, keepdims=True)
    p = np.where(p.cumsum(1) - p < nucleus, p, 0)
    return (p * top_blocked[:, :top_k]).sum(1) / p.sum(1)


def describe(values, setting):
    """답 하나의 요약. risky 는 외국어가 뽑힐 수 있었던 단계의 목록이다."""
    share = foreign_share(values["top_p"], values["top_blocked"], setting["temperature"], setting["top_k"], setting["top_p"])
    risky = [{"step": int(s), "share": float(share[s]), "mass": float(values["mass"][s]), "margin": float(values["margin"][s]),
              "token": int(values["top_id"][s][values["top_blocked"][s].argmax()])} for s in np.flatnonzero(share > 0)]
    return {"max_mass": float(values["mass"].max()), "max_margin": float(values["margin"].max()), "sum_kl": float(values["kl"].sum()),
            "leak_probability": float(1 - np.prod(1 - share)), "risky": risky}


def ask(llm, key, ids, params, steps):
    """요청 하나를 실행한다. (답, 걸린 초, 단계별 값)을 돌려주고, 종료 시각이 되면 None 을 돌려준다."""
    known = set(Path(steps).glob("steps-*.npz"))
    start = time.perf_counter()
    done = dict(E.stream(llm.llm_engine, [(key, ids, params)], STOP_MARGIN))
    if key not in done:
        return None
    seconds, answer = time.perf_counter() - start, done[key]
    E.flush_steps(llm.llm_engine)
    values, missing = read_steps(steps, {key: len(answer.token_ids)}, known)
    if missing:
        raise AssertionError(f"수집기: {key} 의 단계가 빠졌습니다")
    return answer, seconds, values[key]


# ---------------------------------------------------------------------------
# 27B
# ---------------------------------------------------------------------------


def run_pairs(llm, mask, items, setting, store, steps):
    """문항마다 차단 없이, 차단하고 차례로 생성한다. 모두 끝나면 True."""
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    for i, item in enumerate(items):
        ids = list(E.chat_ids(tokenizer, item["prompt"]))
        kinds = ["base", "blocked"] + (["repeat"] if i % REPEAT_EVERY == 0 else [])
        for kind in kinds:
            key = f"{item['key']}/{kind}"
            if key in store.done:
                continue
            extra = {"collect": key, "block_foreign": kind == "blocked"}
            got = ask(llm, key, ids, SamplingParams(seed=SEED, max_tokens=item["max_tokens"], extra_args=extra, **setting), steps)
            if got is None:
                return False
            answer, seconds, values = got
            tokens = list(answer.token_ids)
            foreign = token_flags(mask, tokens)
            if kind == "blocked" and (foreign or foreign_chars(answer.text)):
                raise AssertionError(f"차단했는데 외국어가 나왔습니다: {key}")
            store.add({"key": key, "item": item["key"], "task": item["task"], "kind": kind, "text": answer.text, "ids": tokens,
                       "finish_reason": answer.finish_reason, "seconds": round(seconds, 2), "foreign_tokens": foreign,
                       "found": check(answer.text, item["prompt"]), **describe(values, setting)})
    return True


def step_main(out, tasks):
    from vllm import __version__

    from blocker_torch import ForeignMask

    spec, items = E.models()[MODEL], read_items(tasks)
    setting = spec["answer"]
    meta = {"model": spec["repo"], "revision": spec["revision"], "vllm": __version__, "setting": setting, "seed": SEED,
            "tasks": hashlib.sha256(Path(tasks).read_bytes()).hexdigest(), "items": len(items)}
    pairs = Store(out / "pairs.jsonl", meta)
    start = time.perf_counter()
    llm = E.load(MODEL, out / "steps-main", exact=True)
    loaded = round(time.perf_counter() - start, 1)
    print(f"모델 적재 {loaded}초", flush=True)
    mask = ForeignMask(llm.get_tokenizer())
    finished = run_pairs(llm, mask, items, setting, pairs, out / "steps-main")
    seconds = sum(r["seconds"] for r in pairs.rows)
    return {"finished": finished, "load_seconds": loaded, "answers": len(pairs.rows), "expected_items": len(items), "tokens_per_second": round(sum(len(r["ids"]) for r in pairs.rows) / max(seconds, 1e-9), 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--one", choices=STEPS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pack:
        from experiments.tasks import pool

        rows = choose(pool(json.loads((E.HERE / "kmmlu_subjects.json").read_text())))
        args.pack.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return print(len(rows), "문항")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.one:
        run = {"env": lambda: C.step_env(out), "small": lambda: C.step_small(out, exact=True), "reference": lambda: C.step_reference(out),
               "main": lambda: step_main(out, args.tasks)}[args.one]
        result = run()
        print(args.one, json.dumps(result, ensure_ascii=False), flush=True)
        # 시간이 부족해 멈춘 main 은 끝난 것으로 적지 않는다. 다시 실행하면 이어진다
        return C.write_json(out / f"{args.one}{'' if result.get('finished', True) else '.partial'}.json", result)
    for step in STEPS:
        if (out / f"{step}.json").exists() and step != "env":
            continue
        if subprocess.run([sys.executable, __file__, "--out", str(out), "--tasks", str(args.tasks), "--one", step]).returncode:
            sys.exit(f"실패한 단계: {step}. 뒤 단계는 실행하지 않았습니다")


if __name__ == "__main__":
    os.umask(0o077)
    main()
