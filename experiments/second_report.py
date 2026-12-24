"""2차 실험의 결과를 집계한다. GPU 없이 실행한다.

python experiments/second_report.py runs/second second-tasks.jsonl

계산 방법과 판정 기준은 docs/experiments.md 03절에 결과를 보기 전에 정했다.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.graders import grade  # noqa: E402

MARGIN, DRAWS, GOAL, MIN_ROUNDS = 0.05, 10000, 77, 8
MASS_BINS = [(0.1, 0.5), (0.5, 1.01)]
SHARE_BINS = [(0, 1e-12), (1e-12, 0.5), (0.5, 1.01)]


def boot(values, seed=0):
    """문항을 다시 뽑아 평균의 95% 구간을 구한다. 부호를 뒤집는 검정의 양측 p 값도 구한다."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return {"n": len(v), "mean": float(v.mean()) if len(v) else None}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (DRAWS, len(v)))].mean(1)
    flips = (rng.choice([-1, 1], (DRAWS, len(v))) * v).mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n": len(v), "mean": float(v.mean()), "ci": [float(lo), float(hi)], "sd": float(v.std(ddof=1)),
            "p": float((1 + (np.abs(flips) >= abs(v.mean()) - 1e-12).sum()) / (1 + DRAWS))}


def between(a, b, seed=0):
    """서로 다른 문항으로 이루어진 두 묶음의 평균 차이."""
    a, b, rng = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.random.default_rng(seed)
    if min(len(a), len(b)) < 2:
        return {"n": [len(a), len(b)]}
    d = a[rng.integers(0, len(a), (DRAWS, len(a)))].mean(1) - b[rng.integers(0, len(b), (DRAWS, len(b)))].mean(1)
    return {"n": [len(a), len(b)], "mean": float(a.mean() - b.mean()), "ci": np.quantile(d, [0.025, 0.975]).tolist()}


def verdict(r):
    if r.get("ci") is None:
        return "표본 부족"
    lo, hi = r["ci"]
    inside = -MARGIN < lo and hi < MARGIN
    if hi < 0 or lo > 0:
        return ("차단이 정답률을 떨어뜨림" if hi < 0 else "차단이 정답률을 올림") + (", 크기는 5%p 미만" if inside else "")
    return "차이가 있어도 5%p 미만" if inside else "결론 내리지 못함"


def rounds_done(rows, points):
    """모든 지점의 두 답이 끝난 바퀴의 수. 앞에서부터 이어진 것만 센다."""
    done, n = {r["key"] for r in rows}, 0
    while points and all(f"{p['item']}/{a}/{n}" in done for p in points for a in ("free", "blocked")):
        n += 1
    return n


def per_item(rows, points, items, rounds):
    arms = {(p["item"], a): [] for p in points for a in ("free", "blocked")}
    for r in rows:
        if r["round"] < rounds:
            g = grade(items[r["item"]], r["text"])
            new = bool(r["foreign_tokens"])
            cut = r["finish_reason"] == "length"  # 잘린 답은 정답 표기가 있어도 오답으로 센다
            arms[r["item"], r["arm"]].append({"correct": bool(g["correct"]) and not cut, "parsed": bool(g["parsed"]), "foreign": new, "leak": new and any(f["kind"] == "leak" for f in r["found"]), "cut": cut})
    out, mean = [], lambda x: float(np.mean(x)) if len(x) else None
    for p in points:
        free, blocked = arms[p["item"], "free"], arms[p["item"], "blocked"]
        acc = lambda rs: mean([r["correct"] for r in rs])  # noqa: E731
        row = {**p, "task": items[p["item"]]["task"], "subject": items[p["item"]].get("subject"), "free": acc(free), "blocked": acc(blocked), "gain": acc(blocked) - acc(free),
               "free_parsed": acc([r for r in free if r["parsed"]]), "blocked_parsed": acc([r for r in blocked if r["parsed"]]),
               "foreign_answers": sum(r["foreign"] for r in free), "leak_answers": sum(r["leak"] for r in free),
               "free_foreign": acc([r for r in free if r["foreign"]]), "free_clean": acc([r for r in free if not r["foreign"]]),
               "unparsed": [sum(not r["parsed"] for r in x) for x in (free, blocked)], "cut": [sum(r["cut"] for r in x) for x in (free, blocked)]}
        out.append(row)
    return out


def report(rows, points, items):
    rounds = rounds_done(rows, points)
    if not rounds:
        return {"rounds": 0}
    table = per_item(rows, points, items, rounds)
    high, low = ([r for r in table if r["group"] == g] for g in ("high", "low"))
    gain = lambda rs: [r["gain"] for r in rs]  # noqa: E731
    diff = lambda rs, a, b: [r[a] - r[b] for r in rs if r[a] is not None and r[b] is not None]  # noqa: E731
    main = boot(gain(high))
    count = lambda rs, name, i=None: sum(r[name] if i is None else r[name][i] for r in rs)  # noqa: E731
    return {
        "rounds": rounds, "goal": {"items": len(high) >= GOAL, "rounds": rounds >= MIN_ROUNDS}, "verdict": verdict(main), "high": main, "low": boot(gain(low)), "high_minus_low": between(gain(high), gain(low)),
        "accuracy": {g: {a: float(np.mean([r[a] for r in rs])) if rs else None for a in ("free", "blocked")} for g, rs in (("high", high), ("low", low))},
        "by_mass": [{"from": a, "to": b, **boot(gain([r for r in high if a <= r["mass"] < b]))} for a, b in MASS_BINS],
        "by_share": [{"from": a, "to": b, **boot(gain([r for r in high if a <= r["share"] < b]))} for a, b in SHARE_BINS],
        "by_task": {t: boot(gain([r for r in high if r["task"] == t])) for t in ("kmmlu", "hrm8k")},
        "parsed_only": boot(diff(high, "blocked_parsed", "free_parsed")),
        "foreign_vs_clean": boot(diff(high, "free_foreign", "free_clean")), "blocked_vs_foreign": boot(diff(high, "blocked", "free_foreign")),
        "moved": {"down": sum(r["gain"] <= -0.25 for r in high), "up": sum(r["gain"] >= 0.25 for r in high), "same": sum(r["gain"] == 0 for r in high)},
        "answers": {g: {"each_arm": len(rs) * rounds, "foreign": count(rs, "foreign_answers"), "leak": count(rs, "leak_answers"), "unparsed": [count(rs, "unparsed", i) for i in (0, 1)], "cut": [count(rs, "cut", i) for i in (0, 1)]}
                    for g, rs in (("high", high), ("low", low))},
        "items": table,
    }


def main(directory, tasks):
    directory = Path(directory)
    items = {r["key"]: r for r in map(json.loads, Path(tasks).read_text().splitlines())}
    meta, *rows = map(json.loads, (directory / "branch.jsonl").read_text().splitlines())
    result = {"meta": meta["meta"], **report(rows, json.loads((directory / "points.json").read_text()), items)}
    (directory / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "items"}, ensure_ascii=False, indent=1))
    return result


if __name__ == "__main__":
    main(*sys.argv[1:])
