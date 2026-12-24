"""첫 실행의 결과를 집계한다. GPU 없이 실행한다.

python experiments/first_report.py runs/first first-tasks.jsonl

구간과 판정 기준은 결과를 보기 전에 정했다. 결과를 본 뒤 바꾸지 않는다.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.graders import grade  # noqa: E402
from experiments.measure import wilson  # noqa: E402

MASS_BINS = [0, 1e-3, 1e-2, 0.1, 0.5, 1.0000001]
MARGIN_BINS = [-math.inf, -5, -2, 0, math.inf]
LEAK_BINS = [0, 1e-12, 0.01, 0.1, 1.0000001]
EFFECT = 0.10  # 찾으려는 정답률 차이
TASKS = ("kmmlu", "hrm8k")


def needed_pairs(discordant, effect=EFFECT):
    """McNemar 검정(양측 5%, 검정력 80%)으로 effect 만큼의 차이를 찾는 데 필요한 쌍의 수."""
    d = max(discordant, effect)
    return math.ceil((1.96 * math.sqrt(d) + 0.84 * math.sqrt(d - effect**2)) ** 2 / effect**2)


def mcnemar(a, b):
    """엇갈린 쌍 a, b 개의 양측 정확 검정 p 값."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n) if n else 1.0


def pairs(rows, items):
    """[(차단 없음, 차단함)] 을 채점해 답 하나당 한 줄로 만든다."""
    by = {}
    for r in rows:
        by.setdefault(r["item"], {})[r["kind"]] = r
    out = []
    for key, kinds in by.items():
        if not {"base", "blocked"} <= set(kinds):
            continue
        a, b = kinds["base"], kinds["blocked"]
        split = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), None)
        if split is None and len(a["ids"]) != len(b["ids"]):
            split = min(len(a["ids"]), len(b["ids"]))
        row = {"item": key, "task": a["task"], "mass": a["max_mass"], "margin": a["max_margin"], "leak_probability": a["leak_probability"], "split": split,
               "explained": split is None or any(x["step"] == split for x in a["risky"]), "leaked": any(f["kind"] == "leak" for f in a["found"])}
        if a["task"] in TASKS:
            ga, gb = (grade(items[key], r["text"]) for r in (a, b))
            row |= {"before": ga["correct"], "after": gb["correct"], "parsed": ga["parsed"] and gb["parsed"], "cut": "length" in (a["finish_reason"], b["finish_reason"])}
        out.append(row)
    return out


def change(rows):
    """한 구간의 정답 변화."""
    n = len(rows)
    worse, better = sum(r["before"] and not r["after"] for r in rows), sum(r["after"] and not r["before"] for r in rows)
    need = needed_pairs((worse + better) / n if n else 0)
    return {"n": n, "split": sum(r["split"] is not None for r in rows), "before": sum(r["before"] for r in rows), "after": sum(r["after"] for r in rows),
            "worse": worse, "worse_ci": wilson(worse, n), "better": better, "better_ci": wilson(better, n), "p": mcnemar(worse, better), "needed": need, "enough": n >= need}


def binned(rows, name, edges):
    return [{"from": lo, "to": hi, **change([r for r in rows if lo <= r[name] < hi])} for lo, hi in zip(edges, edges[1:])]


def main(directory, tasks):
    directory = Path(directory)
    items = {r["key"]: r for r in map(json.loads, Path(tasks).read_text().splitlines())}
    meta, *rows = map(json.loads, (directory / "pairs.jsonl").read_text().splitlines())
    paired = pairs(rows, items)
    graded = [r for r in paired if "before" in r]
    base = {r["item"]: r for r in rows if r["kind"] == "base"}
    repeats = [r for r in rows if r["kind"] == "repeat"]
    leaked, plain = sum(r["leaked"] for r in paired), [r for r in paired if not r["item"].startswith("foreign_source")]
    hits = sum(r["leaked"] for r in plain)
    result = {
        "meta": meta["meta"], "pairs": len(paired), "leaked_all": leaked,
        "leak": {"answers": len(plain), "leaked": hits, "ci": wilson(hits, len(plain)), "expected": sum(r["leak_probability"] for r in plain)},
        "repeat": {"n": len(repeats), "same_answer": sum(r["ids"] == base[r["item"]]["ids"] for r in repeats),
                   "max_mass_gap": max((abs(r["max_mass"] - base[r["item"]]["max_mass"]) for r in repeats), default=None)},
        "splits": {"n": sum(r["split"] is not None for r in paired), "explained": sum(r["split"] is not None and r["explained"] for r in paired)},
        "total": change(graded), "by_task": {t: change([r for r in graded if r["task"] == t]) for t in TASKS},
        "unparsed": sum(not r["parsed"] for r in graded), "cut": sum(r["cut"] for r in graded),
        "by_mass": binned(graded, "mass", MASS_BINS), "by_margin": binned(graded, "margin", MARGIN_BINS), "by_leak_probability": binned(graded, "leak_probability", LEAK_BINS),
        "answers": graded,
    }
    (directory / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "answers"}, ensure_ascii=False, indent=1))
    return result


if __name__ == "__main__":
    main(*sys.argv[1:])
