"""첫 실행 결과 문서의 표를 저장된 답에서 다시 계산해 채운다. GPU 없이 실행한다.

python experiments/first_summary.py runs/first first-tasks.jsonl docs/experiments.md docs/first-run-pairs.csv

문서에서 <!-- 표: 이름 --> 와 <!-- 표 끝 --> 사이만 바꾼다.
"""

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.first_report import MASS_BINS, TASKS, pairs  # noqa: E402
from experiments.first_run import read_items  # noqa: E402
from experiments.graders import grade  # noqa: E402
from experiments.measure import wilson  # noqa: E402

NAMES = {"kmmlu": "KMMLU", "hrm8k": "HRM8K", "reasoning": "추론", "long_form": "긴 글", "cjr_topic": "중국, 일본, 러시아 주제",
         "hanja_expert": "한자 전문 분야", "foreign_source": "외국어 원문 제시"}


def rate(k, n):
    """'2/56 (3.6%, 1.0 ~ 12.1%)'"""
    if not n:
        return "0/0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}%, {100 * lo:.1f} ~ {100 * hi:.1f}%)"


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def outcome(graded):
    return ("정답" if graded["correct"] else "오답") if graded["parsed"] else "답 없음"


def summarize(rows, items):
    """(차단 없음, 차단함) 쌍 하나당 한 줄. 값은 차단 없는 답의 모든 단계에서 구한다."""
    by = {(r["item"], r["kind"]): r for r in rows}
    out = []
    for p in pairs(rows, items):
        a, b = by[p["item"], "base"], by[p["item"], "blocked"]
        p |= {"group": p["task"] if p["task"] in TASKS else p["item"].rsplit("-", 1)[0], "kl": a["sum_kl"], "foreign": bool(a["found"]), "blocked_foreign": bool(b["found"] or b["foreign_tokens"])}
        if p["task"] in TASKS:
            p["was"], p["now"] = (outcome(grade(items[p["item"]], r["text"])) for r in (a, b))
            p["scored"] = "답 없음" not in (p["was"], p["now"])
        out.append(p)
    return out


def accuracy(name, rows):
    n = len(rows)
    return [name, n, rate(sum(r["before"] for r in rows), n), rate(sum(r["after"] for r in rows), n),
            rate(sum(r["before"] and not r["after"] for r in rows), n), rate(sum(r["after"] and not r["before"] for r in rows), n)]


def bins(rows, name, edges, label):
    out = []
    for lo, hi in zip(edges, edges[1:]):
        r = [x for x in rows if lo <= x[name] < hi]
        flips = sum(x["before"] != x["after"] for x in r)
        out.append([label(lo, hi), len(r), sum(x["scored"] for x in r), sum(x["split"] is not None for x in r), sum(x["before"] for x in r), sum(x["after"] for x in r), rate(flips, len(r))])
    return out


def span(lo, hi):
    return f"{lo:g} 이상 {min(hi, 1):g} {'이하' if hi > 1 else '미만'}"


def tables(rows, planned):
    graded = [r for r in rows if "before" in r]
    groups = [g for g in NAMES if any((p["task"] if p["task"] in TASKS else p["group"]) == g for p in planned)]
    size = lambda g: sum((p["task"] if p["task"] in TASKS else p["group"]) == g for p in planned)  # noqa: E731
    mine = {g: [r for r in rows if r["group"] == g] for g in groups}
    head = ["쌍", "채점 가능", "답이 달라짐", "차단 전 정답", "차단 후 정답", "정답 여부가 바뀐 쌍"]
    subset = [(NAMES[t], [r for r in graded if r["task"] == t]) for t in TASKS] + [("합계", graded)]
    return {
        "범위": table(["묶음", "계획", "실행", "실행 비율"], [[NAMES[g], size(g), len(mine[g]), f"{100 * len(mine[g]) / size(g):.0f}%"] for g in groups]
                    + [["합계", len(planned), len(rows), f"{100 * len(rows) / len(planned):.0f}%"]]),
        "누출": table(["묶음", "외국 문자가 나온 답", "그중 누출", "차단 후 외국 문자"],
                    [[NAMES[g], f"{sum(r['foreign'] for r in m)}/{len(m)}", rate(sum(r["leaked"] for r in m), len(m)), f"{sum(r['blocked_foreign'] for r in m)}/{len(m)}"] for g, m in mine.items()]),
        "정확도": table(["묶음", "쌍", "차단 전 정답", "차단 후 정답", "정답에서 오답", "오답에서 정답"],
                     [accuracy(n, r) for n, r in subset] + [accuracy(f"{n}, 채점 가능한 쌍만", [x for x in r if x["scored"]]) for n, r in subset]),
        "질량": table(["최대 m", *head], bins(graded, "mass", MASS_BINS, span)),
    }


def fill(text, parts):
    for name, body in parts.items():
        text, n = re.subn(rf"(<!-- 표: {name} -->\n).*?(<!-- 표 끝 -->)", lambda m: f"{m[1]}\n{body}\n\n{m[2]}", text, flags=re.S)
        if n != 1:
            raise ValueError(f"문서에 '{name}' 표 자리가 {n}개입니다")
    return text


def main(directory, tasks, doc, out):
    _, *rows = map(json.loads, (Path(directory) / "pairs.jsonl").read_text().splitlines())
    order = read_items(tasks)
    items = {r["key"]: r for r in order}
    paired = summarize(rows, items)
    keys = ("item", "group", "mass", "margin", "kl", "leak_probability", "split", "foreign", "leaked", "was", "now")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in paired)
    Path(doc).write_text(fill(Path(doc).read_text(), tables(paired, order)))
    plain = [r for r in paired if r["group"] != "foreign_source"]
    graded = [r for r in paired if "before" in r]
    high = [r for r in paired if r["mass"] >= 0.1]
    low = [r for r in paired if r["mass"] < 0.1]
    subjects = [{items[r["item"]]["subject"] for r in paired if r["task"] == "kmmlu"}, {r["subject"] for r in order if r["task"] == "kmmlu"}]
    facts = {
        "앞에서부터 이어진 표본": [r["item"] for r in paired] == [r["key"] for r in order[: len(paired)]],
        "KMMLU 과목": f"{len(subjects[0])}/{len(subjects[1])} {sorted(subjects[0])}",
        "누출(외국어 원문 제외)": rate(sum(r["leaked"] for r in plain), len(plain)),
        "외국 문자가 나온 답(외국어 원문 제외)": rate(sum(r["foreign"] for r in plain), len(plain)),
        "확률로 구한 기댓값": round(sum(r["leak_probability"] for r in plain), 2),
        "답이 달라진 쌍, 전체": rate(sum(r["split"] is not None for r in paired), len(paired)),
        "답이 달라진 쌍, m 0.1 이상": rate(sum(r["split"] is not None for r in high), len(high)),
        "답이 달라진 쌍, m 0.1 미만": rate(sum(r["split"] is not None for r in low), len(low)),
        "채점 문항 m 0.1 이상": [sum(r["mass"] >= 0.1 for r in graded), sum(r["mass"] >= 0.1 and r["scored"] for r in graded)],
        "채점 문항 중 답이 달라진 쌍": [sum(r["split"] is not None for r in graded), sum(r["split"] is not None and r["scored"] for r in graded)],
        "답 시간(초), 토큰": [round(sum(r["seconds"] for r in rows)), sum(len(r["ids"]) for r in rows), len(rows)],
        "KL 합 중앙값(같음, 달라짐)": [sorted(r["kl"] for r in graded if (r["split"] is None) == s)[sum((r["split"] is None) == s for r in graded) // 2] for s in (True, False)],
    }
    print("\n".join(f"{k}: {v}" for k, v in facts.items()))
    return facts


if __name__ == "__main__":
    main(*sys.argv[1:])
