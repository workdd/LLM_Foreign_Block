"""2차 실험 결과 문서의 표와 그림을 report.json 에서 채운다. GPU 없이 실행한다.

python experiments/second_summary.py runs/second second-tasks.jsonl docs/experiments.md docs/second-run-items.csv docs/second-run.svg

문서에서 <!-- 표: 이름 --> 와 <!-- 표 끝 --> 사이만 바꾼다. 원자료가 없는 문항 원문은 어디에도 쓰지 않는다.
"""

import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.first_summary import fill, rate, table  # noqa: E402
from experiments.graders import grade  # noqa: E402
from experiments.second_run import HANJA  # noqa: E402

INK, SOFT, GRID, HIGH, LOW = "#1f2328", "#59636e", "#d8dee4", "#2a78d6", "#8c959f"


def points(x):
    return "0.0" if abs(x) < 5e-4 else f"{100 * x:+.1f}"


def effect(r):
    """'+1.2 (-0.5 ~ +2.9)'"""
    if r.get("mean") is None:
        return "없음"
    return points(r["mean"]) + (f" ({points(r['ci'][0])} ~ {points(r['ci'][1])})" if "ci" in r else "")


def span(lo, hi):
    return "0" if hi < 1e-6 else (f"{lo:g} 이상" if hi > 1 else f"{lo:g} 이상 {hi:g} 미만" if lo > 1e-6 else f"0 초과 {hi:g} 미만")


def screen_table(rows, items, chosen):
    def group(r):
        item = items[r["item"]]
        if item["task"] == "hrm8k":
            return "HRM8K"
        return "KMMLU 한자어가 많은 8개 과목" if (item.get("subject") or "") in names else "KMMLU 나머지 37개 과목"

    names = {h.replace("-", " ") for h in HANJA} | set(HANJA)
    out = []
    for name in ("KMMLU 한자어가 많은 8개 과목", "KMMLU 나머지 37개 과목", "HRM8K", "합계"):
        part = [r for r in rows if name in ("합계", group(r))]
        n = len(part)
        correct = sum(bool(grade(items[r["item"]], r["text"])["correct"]) for r in part)
        out.append([name, n, rate(sum(any(f["kind"] == "leak" for f in r["found"]) for r in part), n), rate(sum(r["item"] in chosen for r in part), n), rate(correct, n),
                    sum(r["finish_reason"] == "length" for r in part)])
    return table(["묶음", "푼 문항", "누출이 난 답", "m 0.1 이상으로 고른 문항", "정답", "잘린 답"], out)


def tables(report, screen, items):
    acc, ans = report["accuracy"], report["answers"]
    percent = lambda x: "없음" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    row = lambda name, r: [name, r["n"], effect(r)]  # noqa: E731
    chosen = {r["item"] for r in report["items"] if r["group"] == "high"}
    names = {"high": "m 0.1 이상", "low": "대조(m 0.05 미만)"}
    return {
        "2차 선별": screen_table(screen, items, chosen),
        "2차 결과": table(["묶음", "문항", "차단하지 않은 정답률", "차단한 정답률", "차이(%p, 95% 구간)"], [[names[g], report[g]["n"], percent(acc[g]["free"]), percent(acc[g]["blocked"]), effect(report[g])] for g in names]),
        "2차 세부": table(["m 이 0.1 이상인 문항의 구분", "문항", "차이(%p, 95% 구간)"],
                       [row(f"지점의 m {span(b['from'], b['to'])}", b) for b in report["by_mass"]] + [row(f"외국어가 뽑힐 확률 {span(b['from'], b['to'])}", b) for b in report["by_share"]]
                       + [row(t.upper(), report["by_task"][t]) for t in ("kmmlu", "hrm8k")] + [row("정답 표기가 있는 답만", report["parsed_only"])]),
        "2차 답": table(["묶음", "한쪽 답의 수", "차단하지 않은 답 중 외국 문자", "그중 누출", "정답 표기 없음(차단 전, 후)", "잘린 답(차단 전, 후)"],
                      [[names[g], a["each_arm"], a["foreign"], a["leak"], ", ".join(map(str, a["unparsed"])), ", ".join(map(str, a["cut"]))] for g, a in ans.items()]),
    }


def figure(report):
    """문항마다 점 하나. 가로는 지점의 m(로그 눈금), 세로는 정답률 차이. 묶음 평균과 95% 구간을 오른쪽에 둔다."""
    w, h, left, top, bottom, plot = 860, 430, 70, 64, 64, 560
    y = lambda v: top + (1 - v) / 2 * (h - top - bottom)  # noqa: E731
    low_x = 1e-6
    x = lambda m: left + plot * (math.log10(max(m, low_x)) - math.log10(low_x)) / -math.log10(low_x)  # noqa: E731
    text = lambda a, b, s, size=13, fill=SOFT, anchor="middle", extra="": f'<text x="{a:.1f}" y="{b:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>'  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="-apple-system, \'Noto Sans KR\', sans-serif" role="img" aria-label="지점의 외국어 확률과 차단에 따른 정답률 차이">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>', text(left, 24, "문항마다 차단한 정답률에서 차단하지 않은 정답률을 뺀 값", 15, INK, "start", ' font-weight="600"')]
    for v in (-1, -0.5, 0, 0.5, 1):
        out += [f'<line x1="{left}" x2="{left + plot}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{SOFT if v == 0 else GRID}"/>', text(left - 8, y(v) + 4, f"{100 * v:+.0f}%p" if v else "0", 12, anchor="end")]
    for e in range(-6, 1, 1):
        out.append(text(x(10**e), h - bottom + 20, f"{10.0**e:g}" if e > -5 else f"1e{e}", 12))
    out.append(text(left + plot / 2, h - 14, "갈라 생성한 지점에서 외국어 토큰이 받은 확률의 합 m (로그 눈금)", 13))
    seen = {}
    for r in sorted(report["items"], key=lambda r: r["item"]):
        a, b = x(r["mass"]), y(r["gain"])
        k = seen[round(a / 7), round(b / 7)] = seen.get((round(a / 7), round(b / 7)), 0) + 1  # 겹친 점은 위아래로 조금씩 벌린다
        b += min(k // 2, 4) * (1 if k % 2 else -1)
        color = HIGH if r["group"] == "high" else LOW
        out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{color}" fill-opacity="0.55" stroke="#ffffff" stroke-width="0.7"/>')
    side, zoom = left + plot + 60, 0.15
    yz = lambda v: top + (zoom - max(-zoom, min(zoom, v))) / (2 * zoom) * (h - top - bottom)  # noqa: E731
    right = w - 20
    out.append(text((side + right) / 2, 46, "평균과 95% 구간, 눈금 확대", 12))
    out.append(f'<rect x="{side}" y="{yz(0.05):.1f}" width="{right - side}" height="{yz(-0.05) - yz(0.05):.1f}" fill="#f0f3f6"/>')
    for v in (-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15):
        out += [f'<line x1="{side}" x2="{right}" y1="{yz(v):.1f}" y2="{yz(v):.1f}" stroke="{SOFT if v == 0 else GRID}"/>', text(side - 6, yz(v) + 4, f"{100 * v:+.0f}" if v else "0", 11, anchor="end")]
    for i, (g, name, color) in enumerate((("high", "m 0.1 이상", HIGH), ("low", "대조", LOW))):
        r, a = report[g], side + (right - side) * (0.28 + 0.44 * i)
        if "ci" in r:
            out.append(f'<line x1="{a:.1f}" x2="{a:.1f}" y1="{yz(r["ci"][0]):.1f}" y2="{yz(r["ci"][1]):.1f}" stroke="{color}" stroke-width="3"/>')
        if r.get("mean") is not None:
            out += [f'<circle cx="{a:.1f}" cy="{yz(r["mean"]):.1f}" r="6" fill="{color}" stroke="#ffffff" stroke-width="2"/>', text(a, h - bottom + 20, name, 12, INK), text(a, h - bottom + 36, f"{r['n']}문항", 11)]
    out += [f'<circle cx="{left + 6}" cy="44" r="4.5" fill="{HIGH}"/>', text(left + 16, 48, "m 0.1 이상", 12, INK, "start"), f'<circle cx="{left + 106}" cy="44" r="4.5" fill="{LOW}"/>', text(left + 116, 48, "대조", 12, INK, "start")]
    return "\n".join(out + ["</svg>"]) + "\n"


def main(directory, tasks, doc, out, picture):
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    items = {r["key"]: r for r in map(json.loads, Path(tasks).read_text().splitlines())}
    _, *screen = map(json.loads, (directory / "screen.jsonl").read_text().splitlines())
    keys = ("item", "group", "task", "subject", "step", "mass", "margin", "share", "free", "blocked", "gain", "foreign_answers", "leak_answers")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in report["items"])
    Path(picture).write_text(figure(report))
    Path(doc).write_text(fill(Path(doc).read_text(), tables(report, screen, items)))


if __name__ == "__main__":
    main(*sys.argv[1:])
