"""2차 실험의 단계별 기록으로 차단이 확률을 바꾸는 모습을 그린다. GPU 없이 실행한다.

python experiments/logit_view.py runs/second second-tasks.jsonl 토크나이저_폴더 logit-view.html docs

second_report.py 를 먼저 실행해야 한다. 어휘 전체의 로짓은 저장하지 않았으므로 단계마다 남긴 외국어 확률 합,
가장 높은 외국어 로짓과 허용 로짓의 차이, 상위 후보만 쓴다. HTML 에는 모델이 쓴 답의 일부가 들어가고 문항과 같은 글은 가린다.
"""

import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.graders import grade  # noqa: E402

UP, SAME, DOWN = "#257de0", "#5c5c5c", "#ec4647"
INK, SOFT, GRID = "#191919", "#666666", "#dddddd"
HEAT = [(0.01, "#ededed"), (0.1, "#fbd3bb"), (0.5, "#f59a62"), (1.01, "#cf4a0c")]  # 외국어 확률이 이 값보다 작으면 이 색
DENSITY = ["#f3f3f3", "#ececec", "#e5e5e5", "#dedede", "#d7d7d7", "#d0d0d0", "#c9c9c9", "#c2c2c2", "#bbbbbb", "#b4b4b4", "#adadad"]
STEP, LAST, SAME_TEXT = 20, 400, 8
MARGINS, ODDS = np.arange(-30, 16.01, 0.5), np.arange(-10, 6.01, 0.2)
esc = html.escape


# ---------------------------------------------------------------------------
# 자료
# ---------------------------------------------------------------------------


def lines(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


class Traces:
    """답별 단계 기록. 키는 문항, 또는 문항/쪽/바퀴 이다."""

    def __init__(self, directory):
        self.where = {}
        for path in sorted(Path(directory).glob("trace-*.npz")):
            with np.load(path) as data:
                z = {c: data[c] for c in data.files}
            ends = z["lengths"].cumsum()
            z["row"] = np.full(len(z["mass"]), -1)
            z["row"][z["hot"]] = np.arange(len(z["hot"]))
            for key, a, b in zip(z["keys"].tolist(), ends - z["lengths"], ends):
                self.where[key] = z, int(a), int(b)

    def column(self, key, name):
        z, a, b = self.where[key]
        return z[name][a:b]

    def top(self, key, step):
        """(차단 전 상위 후보 [ID, 확률, 외국어], 가장 높은 허용 후보의 확률)"""
        z, a, _ = self.where[key]
        i, row = a + step, z["row"][a + step]
        names = ("hot_top_id", "hot_top_p", "hot_top_blocked") if row >= 0 else ("top_id", "top_p", "top_blocked")
        found = [[int(t), float(p), bool(b)] for t, p, b in zip(*(z[n][row if row >= 0 else i] for n in names))]
        allowed = float(z["hot_allowed_p"][row][0]) if row >= 0 else max(p for _, p, b in found if not b)
        return found, allowed


def odds(m):
    """확률의 로그 승산(밑 10). 0 이면 50%, -2 이면 약 1% 다."""
    m = np.clip(np.asarray(m, dtype=float), 1e-12, 1 - 1e-9)
    return np.log10(m / (1 - m))


def pieces(ids, decode):
    """토큰을 온전한 글자 단위로 묶는다. [(시작, 끝, 글)]"""
    out, start = [], 0
    for end in range(1, len(ids) + 1):
        text = decode(ids[start:end])
        if "\ufffd" not in text or end - start >= 4 or end == len(ids):
            out.append((start, end, text.replace("\ufffd", "")))
            start = end
    return out


def hide(parts, prompt):
    """문항과 SAME_TEXT 글자 이상 이어서 같은 조각의 번호. 띄어쓰기와 문장부호는 무시한다."""
    letters = lambda t: "".join(c for c in t if c.isalnum())  # noqa: E731
    plain, owner = "", []
    for i, (_, _, text) in enumerate(parts):
        t = letters(text)
        plain, owner = plain + t, owner + [i] * len(t)
    source, same = letters(prompt), set()
    for i in range(len(plain) - SAME_TEXT + 1):
        if plain[i : i + SAME_TEXT] in source:
            same.update(owner[i : i + SAME_TEXT])
    return same


def pick_stories(items, rows, ok):
    """정답률이 가장 많이 오른 3문항과 내린 3문항, 그대로인 2문항(늘 맞은 것과 늘 틀린 것 중 누출이 가장 잦은 문항).

    바퀴는 문항의 변화와 같은 방향으로 갈린 첫 바퀴다. 그대로인 문항은 외국어가 나온 첫 바퀴다.
    """
    high = [r for r in items if r["group"] == "high"]
    order = sorted(high, key=lambda r: (-r["gain"], -r["mass"]))
    calm = lambda v: max((r for r in high if r["free"] == r["blocked"] == v), key=lambda r: (r["leak_answers"], r["mass"]))  # noqa: E731
    out = []
    for kind, chosen in (("up", order[:3]), ("down", sorted(high, key=lambda r: (r["gain"], -r["mass"]))[:3]), ("same", [calm(1), calm(0)])):
        for r in chosen:
            rounds = [s for k, i, arm, s in rows if i == r["item"] and arm == "free"]
            fits = {"up": lambda s: not ok(r["item"], "free", s) and ok(r["item"], "blocked", s), "down": lambda s: ok(r["item"], "free", s) and not ok(r["item"], "blocked", s),
                    "same": lambda s: bool(rows[f"{r['item']}/free/{s}", r["item"], "free", s]["foreign_tokens"])}[kind]
            out.append((kind, r, next(s for s in sorted(rounds) if fits(s))))
    return out


def collect(directory, tasks, tokenizer):
    directory = Path(directory)
    report, tasks = json.loads((directory / "report.json").read_text()), {r["key"]: r for r in lines(tasks)}
    rounds, items, traces = report["rounds"], report["items"], Traces(directory)
    screen = {r["item"]: r for r in lines(directory / "screen.jsonl")[1:]}
    rows = {(r["key"], r["item"], r["arm"], r["round"]): r for r in lines(directory / "branch.jsonl")[1:] if r["round"] < rounds}
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)  # noqa: E731
    name = lambda r: "HRM8K 수학" if r["task"] == "hrm8k" else f"KMMLU {r['subject']}"  # noqa: E731

    def ok(item, arm, s):
        r = rows[f"{item}/{arm}/{s}", item, arm, s]
        return grade(tasks[item], r["text"])["correct"] and r["finish_reason"] != "length"

    points = []
    for r in items:
        found, allowed = traces.top(r["item"], r["step"])
        shown = [[decode([t]) or "(끝)", round(p, 4), b] for t, p, b in found[:6]]
        points.append({"name": name(r), "group": r["group"], "m": r["mass"], "allowed": allowed, "margin": float(traces.column(r["item"], "margin")[r["step"]]),
                       "free": r["free"], "blocked": r["blocked"], "gain": r["gain"], "top": [["(글자 일부)" if "\ufffd" in t else t, p, b] for t, p, b in shown]})

    keys = list(screen) + [k[0] for k in rows]
    mass, margin = (np.concatenate([traces.column(k, c) for k in keys]) for c in ("mass", "margin"))
    grid, _, _ = np.histogram2d(margin.clip(MARGINS[0], MARGINS[-1] - 1e-6), odds(mass).clip(ODDS[0], ODDS[-1] - 1e-6), (MARGINS, ODDS))

    return {"rounds": rounds, "points": points, "grid": grid.astype(int).tolist(), "steps": len(mass), "foreign_first": int((margin > 0).sum()), "after": after(items, rows, traces),
            "stories": [story(k, r, s, tasks, rows, screen, traces, decode, name, ok) for k, r, s in pick_stories(items, rows, ok)]}


def after(items, rows, traces, draws=2000):
    """갈라진 뒤 STEP 토큰마다 두 쪽의 평균 외국어 확률. 문항 안에서 먼저 평균하고 문항을 다시 뽑아 구간을 구한다."""
    high, out = [r["item"] for r in items if r["group"] == "high"], []
    edges = [(0, 1), *((a, a + STEP) for a in range(1, LAST, STEP))]
    values = {}
    for key, item, arm, _ in rows:
        m = traces.column(key, "mass")
        for j, (a, b) in enumerate(edges):
            if len(m) > a:
                values.setdefault((arm, j, item), []).append(float(m[a:b].mean()))
    for j, (a, b) in enumerate(edges):
        both = [i for i in high if (("free", j, i) in values and ("blocked", j, i) in values)]
        if not both:  # 이 위치까지 간 답이 두 쪽에 모두 있는 문항이 없다
            break
        x = np.array([[np.mean(values[arm, j, i]) for arm in ("free", "blocked")] for i in both])
        rng = np.random.default_rng(0)
        means = x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
        gap = means[:, 1] - means[:, 0]
        row = {"from": a, "to": b - 1, "items": len(both), "gap": [float((x[:, 1] - x[:, 0]).mean()), *map(float, np.quantile(gap, [0.025, 0.975]))]}
        for c, arm in enumerate(("free", "blocked")):
            row[arm] = [float(x[:, c].mean()), *map(float, np.quantile(means[:, c], [0.025, 0.975]))]
            row[f"{arm}_answers"] = sum(len(values.get((arm, j, i), ())) for i in high)
        out.append(row)
    return out


def story(kind, r, s, tasks, rows, screen, traces, decode, name, ok):
    item, start = r["item"], r["start"]

    def tokens(ids, mass, foreign, lead=()):
        parts = pieces(ids, decode)
        same = hide(parts, tasks[item]["prompt"])
        return [[None if i in same else t, float(f"{max(mass[a:b]):.3g}"), int(any(a <= f < b for f in foreign))] for i, (a, b, t) in enumerate(parts)]

    out = {"kind": kind, "name": name(r), "free": r["free"], "blocked": r["blocked"], "m": r["mass"], "round": s + 1, "start": start, "arms": {},
           "prefix": tokens(screen[item]["ids"][:start], traces.column(item, "mass")[:start], ())}
    for arm in ("free", "blocked"):
        key = f"{item}/{arm}/{s}"
        a = rows[key, item, arm, s]
        out["arms"][arm] = {"ok": bool(ok(item, arm, s)), "cut": a["finish_reason"] == "length", "tokens": tokens(a["ids"], traces.column(key, "mass"), a["foreign_tokens"])}
    return out


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------


def tx(x, y, s, size=13, fill=SOFT, anchor="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{extra}>{esc(s)}</text>'


def ln(x1, y1, x2, y2, c=GRID, w=1, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{extra}/>'


def pct(x):
    return f"{100 * x:.1f}%"


def kind(gain):
    return "up" if gain > 0 else "down" if gain < 0 else "same"


def mark(x, y, gain, r, extra="", op=0.85):
    """올랐으면 위 세모, 내렸으면 아래 세모, 같으면 동그라미."""
    style = f'fill="{ {"up": UP, "down": DOWN, "same": SAME}[kind(gain)] }" fill-opacity="{op}" stroke="#fff" stroke-width="0.8"{extra}'
    if gain == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r * 0.85:.1f}" {style}/>'
    d = -1 if gain > 0 else 1
    return f'<path d="M{x:.1f} {y + d * r * 1.25:.1f}L{x - r * 1.1:.1f} {y - d * r * 0.75:.1f}L{x + r * 1.1:.1f} {y - d * r * 0.75:.1f}Z" {style}/>'


def legend(x, y, gap):
    out = []
    for g, text in ((1, "정답률이 오름"), (0, "같음"), (-1, "내림")):
        out += [mark(x, y - 4, g, 5, op=1), tx(x + 10, y, text, 12, INK)]
        x += gap if g else gap * 0.55
    return out


def svg(w, h, body, label, extra=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h:.0f}" width="{w}" height="{h:.0f}" role="img" aria-label="{esc(label)}"{extra}>{"".join(body)}</svg>'


def triangle(data, w):
    slim = w < 500
    side = min(w - (24 if slim else 200), 620)
    left, top = (w - side) / 2, 74 if slim else 62
    height = side * math.sqrt(3) / 2

    def at(m, first):  # 위 꼭짓점 외국어, 왼쪽 1순위 허용, 오른쪽 나머지 허용
        rest = max(0.0, 1 - m - first)
        return left + side * (rest + m / 2), top + height * (1 - m)

    a, b, c = at(1, 0), at(0, 1), at(0, 0)
    out = [f'<path d="M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}L{c[0]:.1f} {c[1]:.1f}Z" fill="#fafafa" stroke="{SOFT}"/>', *legend(10, 16, 104)]
    for m in (0.25, 0.5, 0.75):
        p, q = at(m, 1 - m), at(m, 0)
        out += [ln(*p, *q), tx(q[0] + 6, q[1] + 4, f"외국어 {100 * m:.0f}%" if not slim else f"{100 * m:.0f}%", 11)]
    out += [tx(a[0], a[1] - 10, "외국어 토큰 100%", 13, INK, "middle"), tx(b[0], b[1] + 20, "1순위 허용 토큰 100%" if not slim else "1순위 허용 100%", 12.5, INK),
            tx(c[0], c[1] + 20, "나머지 허용 토큰 100%" if not slim else "나머지 허용 100%", 12.5, INK, "end")]
    order = sorted(range(len(data["points"])), key=lambda i: (data["points"][i]["gain"] != 0, data["points"][i]["group"] == "high"))
    for i in order:
        p = data["points"][i]
        s, e = at(p["m"], p["allowed"]), at(0, p["allowed"] / (1 - p["m"]))
        color = {"up": UP, "down": DOWN, "same": SAME}[kind(p["gain"])]
        out += [ln(*s, *e, color, 1.1, f' stroke-opacity="{0.3 if p["gain"] == 0 else 0.7}"'), ln(e[0], e[1] - 3, e[0], e[1] + 3, color, 1.2)]
    for i in order:
        p = data["points"][i]
        x, y = at(p["m"], p["allowed"])
        tip = f"{p['name']} | 외국어 {pct(p['m'])} | 정답률 {pct(p['free'])}에서 {pct(p['blocked'])}"
        out.append(mark(x, y, p["gain"], 3.8 if slim else 5, f' class="pt" tabindex="0" data-i="{i}" data-t="{esc(tip)}"'))
    return w, top + height + 32, out


def margin_map(data, w):
    slim = w < 500
    left, right, top, h = (62, w - 6, 60, 400) if slim else (72, w - 14, 40, 500)
    bottom = h - 48
    x = lambda v: left + (right - left) * (max(MARGINS[0], min(MARGINS[-1], v)) - MARGINS[0]) / (MARGINS[-1] - MARGINS[0])  # noqa: E731
    y = lambda v: bottom - (bottom - top) * (max(ODDS[0], min(ODDS[-1], v)) - ODDS[0]) / (ODDS[-1] - ODDS[0])  # noqa: E731
    grid = np.array(data["grid"])
    peak, out = math.log10(grid.max()), []
    for i, j in zip(*np.nonzero(grid)):
        color = DENSITY[int(math.log10(grid[i, j]) / peak * (len(DENSITY) - 1))]
        out.append(f'<rect x="{x(MARGINS[i]):.1f}" y="{y(ODDS[j + 1]):.1f}" width="{x(MARGINS[1]) - x(MARGINS[0]) + 0.3:.1f}" height="{y(ODDS[0]) - y(ODDS[1]) + 0.3:.1f}" fill="{color}"/>')
    for m, name in ((1e-8, "0.000001%"), (1e-6, "0.0001%"), (1e-4, "0.01%"), (1e-2, "1%"), (0.5, "50%"), (0.99, "99%"), (0.9999, "99.99%")):
        v = float(odds(m))
        out += [ln(left, y(v), right, y(v), GRID, 0.6), tx(left - 5, y(v) + 4, name, 10 if slim else 11, anchor="end")]
    for v in range(-30, 16, 10):
        out += [ln(x(v), bottom, x(v), bottom + 4, SOFT), tx(x(v), bottom + 18, f"{v:+d}" if v else "0", 12, anchor="middle")]
    out += [ln(x(0), top, x(0), bottom, INK, 1.3, ' stroke-dasharray="4 3"'), tx(x(0) - 6, top + 14, "허용 토큰이 1순위", 12, INK, "end"), tx(x(0) + 6, bottom - 8, "외국어가 1순위", 12, INK),
            tx((left + right) / 2, bottom + 38, "가장 높은 외국어 로짓 - 가장 높은 허용 로짓", 12 if slim else 13, INK, "middle"), *legend(10, 16, 104)]
    out += [f'<rect x="{(10 if slim else 330) + 11 * i}" y="{28 if slim else 6}" width="11" height="11" fill="{c}"/>' for i, c in enumerate(DENSITY)]
    out.append(tx(138 if slim else 458, 38 if slim else 16, f"단계 수: 1 ~ {grid.max():,} (진할수록 많음)", 12, INK))
    for i in sorted(range(len(data["points"])), key=lambda i: data["points"][i]["gain"] != 0):
        p = data["points"][i]
        tip = f"{p['name']} | 로짓 차이 {p['margin']:+.1f} | 외국어 {100 * p['m']:.2g}% | 정답률 {pct(p['free'])}에서 {pct(p['blocked'])}"
        out.append(mark(x(p["margin"]), y(float(odds(p["m"]))), p["gain"], 3.4 if slim else 4.4, f' class="pt" tabindex="0" data-t="{esc(tip)}"', 1))
    return w, h, out


def after_chart(data, w):
    slim, rows = w < 500, data["after"][1:]
    left, right, top, mid = (44, w - 8, 44, 270) if slim else (64, w - 14, 34, 310)
    low, h = mid + 50, mid + 160
    x = lambda v: left + (right - left) * v / LAST  # noqa: E731
    big = max(r[a][2] for r in rows for a in ("free", "blocked"))
    unit = next(u for u in (0.002, 0.005, 0.01, 0.02, 0.05) if big / u <= 6)
    high = unit * math.ceil(big / unit)
    y = lambda v: mid - (mid - top) * v / high  # noqa: E731
    out = []
    for i in range(round(high / unit) + 1):
        out += [ln(left, y(i * unit), right, y(i * unit)), tx(left - 6, y(i * unit) + 4, f"{100 * i * unit:g}%", 12, anchor="end")]
    total = max(r["free_answers"] for r in data["after"])
    z = lambda n: h - 40 - (h - 40 - low) * n / total  # noqa: E731
    out += [ln(left, z(0), right, z(0)), ln(left, z(total), right, z(total)), tx(left - 6, z(0) + 4, "0", 11, anchor="end"), tx(left - 6, z(total) + 4, f"{total:,}", 11, anchor="end"),
            tx(left, low - 10, "아직 쓰고 있는 답의 수", 12, INK)]
    for i, (arm, c) in enumerate((("free", SAME), ("blocked", UP))):
        center = [(r["from"] + r["to"]) / 2 for r in rows]
        band = [f"{x(v):.1f},{y(r[arm][2]):.1f}" for v, r in zip(center, rows)] + [f"{x(v):.1f},{y(r[arm][1]):.1f}" for v, r in list(zip(center, rows))[::-1]]
        out.append(f'<polygon points="{" ".join(band)}" fill="{c}" fill-opacity="0.18"/>')
        out.append(f'<polyline points="{" ".join(f"{x(v):.1f},{y(r[arm][0]):.1f}" for v, r in zip(center, rows))}" fill="none" stroke="{c}" stroke-width="2"/>')
        out.append(f'<polyline points="{" ".join(f"{x(v):.1f},{z(r[arm + "_answers"]):.1f}" for v, r in zip(center, rows))}" fill="none" stroke="{c}" stroke-width="2"/>')
        out += [ln(10 + i * 122, 14, 30 + i * 122, 14, c, 4), tx(36 + i * 122, 18, ("차단 안 함", "차단함")[i], 12, INK)]
        for v, r in zip(center, rows):
            tip = f"{r['from']} ~ {r['to']}번째 토큰, {('차단 안 함', '차단함')[i]}: {100 * r[arm][0]:.2f}% ({100 * r[arm][1]:.2f} ~ {100 * r[arm][2]:.2f}%), 답 {r[arm + '_answers']:,}개"
            out.append(f'<circle cx="{x(v):.1f}" cy="{y(r[arm][0]):.1f}" r="4" fill="{c}" stroke="#fff" class="pt" tabindex="0" data-t="{esc(tip)}"/>')
    for v in range(0, LAST + 1, 100):
        out += [ln(x(v), z(0), x(v), z(0) + 4, SOFT), tx(x(v), z(0) + 18, f"{v}", 12, anchor="middle" if v < LAST else "end")]
    out.append(tx((left + right) / 2, h - 4, "갈라진 뒤의 토큰 수", 13, INK, "middle"))
    return w, h, out


def heat(m):
    return next(c for limit, c in HEAT if m < limit)


def strip(tokens, widest):
    """토큰 하나가 막대 하나인 띠. 실제로 나온 외국어는 아래에 검은 표시를 단다."""
    thick = max(1, widest / 300)  # 휴대폰에서도 한 토큰이 보이는 굵기
    body = [f'<rect width="{len(tokens)}" height="16" fill="{HEAT[0][1]}"/>']
    for _, m, f, i in sorted(((t, m, f, i) for i, (t, m, f) in enumerate(tokens) if m >= HEAT[0][0] or f), key=lambda r: r[1]):
        body.append(f'<rect x="{i}" width="{thick:.2f}" height="16" fill="{heat(m)}"/>' + (f'<rect x="{i}" y="17" width="{thick:.2f}" height="5" fill="{INK}"/>' if f else ""))
    return f'<svg class="strip" viewBox="0 0 {widest} 22" preserveAspectRatio="none" role="img" aria-label="토큰별 외국어 확률">{"".join(body)}</svg>'


def words(tokens):
    out, hidden = [], False
    for t, m, f in tokens:
        if t is None:
            if not hidden:
                out.append('<i class="cover">[문항과 같은 글]</i>')
            hidden = True
            continue
        hidden = False
        text = esc(t).replace("\n", "<br>")
        out.append(text if m < HEAT[0][0] and not f else f'<span class="pt{" out" if f else ""}" style="background:{heat(m)}{";color:#fff" if m >= 0.5 else ""}" data-t="외국어 확률 {pct(m)}{", 실제로 나온 외국어" if f else ""}">{text}</span>')
    return "".join(out)


def stories(data):
    """문항마다 앞부분, 차단하지 않은 답, 차단한 답을 위아래로 놓는다."""
    label = {"up": "오름", "down": "내림", "same": "그대로"}
    options = "".join(f'<option value="{i}">{label[s["kind"]]}: {esc(s["name"])} ({pct(s["free"])}에서 {pct(s["blocked"])})</option>' for i, s in enumerate(data["stories"]))
    out = [f'<label class="pick">문항 고르기 <select id="story">{options}</select></label>']
    keys = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for (_, c), n in zip(HEAT, ("1% 미만", "1 ~ 10%", "10 ~ 50%", "50% 이상")))
    out.append(f'<div class="keys">외국어 확률 {keys}<span><i style="background:{INK};height:5px"></i>실제로 나온 외국어</span></div>')
    for i, s in enumerate(data["stories"]):
        widest = max(len(a["tokens"]) for a in s["arms"].values())
        body = [f'<p>{s["round"]}번째로 쓴 답입니다. 앞의 {s["start"]}토큰은 두 답이 같습니다. 갈라진 지점의 외국어 확률은 {pct(s["m"])}입니다.</p>',
                f'<div class="arm"><b>같은 앞부분</b><div class="words">{"… " if len(s["prefix"]) > 30 else ""}{words(s["prefix"][-30:])}</div></div>']
        for arm, title in (("free", "차단 안 함"), ("blocked", "차단함")):
            a = s["arms"][arm]
            t = a["tokens"]
            text = words(t) if len(t) <= 130 else f'{words(t[:95])}<i class="cover"> … {len(t) - 125}조각 줄임 … </i>{words(t[-30:])}'
            result = "정답" if a["ok"] else "길이 제한에 걸려 오답" if a["cut"] else "오답"
            body.append(f'<div class="arm"><b>{title}: {result}</b>{strip(t, widest)}<div class="words">{text}</div></div>')
        out.append(f'<div class="story"{"" if i == 0 else " hidden"}>{"".join(body)}</div>')
    return "".join(out)


CSS = """
[data-i].on{stroke:#191919;stroke-width:2.5;fill-opacity:1}
.strip{display:block;width:100%;height:22px;margin:6px 0}.arm{border:1px solid #ddd;padding:10px 12px;margin:8px 0}.words{font-size:14px;line-height:1.75;overflow-wrap:anywhere;word-break:normal}
.words span{border-radius:2px}.words .out{outline:1.5px solid #191919}.cover{color:#777;font-size:12px}.pick{display:block;font-weight:600;margin:10px 0}.pick select{display:block;width:100%;margin-top:6px;padding:8px;font:inherit;
font-weight:400;border:1px solid #888;border-radius:4px;background:#fff;color:#191919}
.keys{font-size:13px;color:#444}.keys span{display:inline-block;margin-left:10px}.keys i{display:inline-block;width:14px;height:12px;margin-right:4px}
#point{border:1px solid #cfcfcf;padding:12px 14px;margin:0 0 16px;font-size:14px}
#point .r{display:grid;grid-template-columns:minmax(80px,150px) 1fr 1fr;gap:8px;align-items:center;margin:3px 0}#point .b{display:block;height:11px;border-radius:2px;min-width:1px}
"""

JS = """
const detail=i=>{const p=POINTS[i],f=v=>(100*v).toFixed(1)+'%',box=document.getElementById('point');box.replaceChildren();document.querySelectorAll('[data-i]').forEach(e=>e.classList.toggle('on',+e.dataset.i===i));
const add=(to,tag,text,cls)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;to.append(e);return e};
add(box,'b',p.name+' (외국어 확률 '+f(p.m)+')');add(box,'div','정답률: 차단 안 함 '+f(p.free)+', 차단함 '+f(p.blocked));
const head=add(box,'div',null,'r');['상위 후보','차단 전','차단 후'].forEach(t=>add(head,'span',t));
p.top.forEach(([t,q,x])=>{const r=add(box,'div',null,'r');add(r,'span',(t.trim()||'(공백)')+(x?' (외국어)':''));
[[q,'#8a8a8a'],[x?0:q/(1-p.m),'#257de0']].forEach(([v,c])=>{const s=add(r,'span',v?f(v):'0% (막힘)'),b=document.createElement('i');b.className='b';b.style.cssText='width:'+Math.min(100,100*v)+'%;background:'+(v?c:'transparent');s.append(b)})})};
document.addEventListener('click',e=>{const s=e.target.closest('svg');if(!s)return;
const all=[...s.querySelectorAll('[data-i]')].map(p=>{const b=p.getBoundingClientRect();return[Math.hypot(b.x+b.width/2-e.clientX,b.y+b.height/2-e.clientY),+p.dataset.i]}).filter(a=>a[0]<24).sort((a,b)=>a[0]-b[0]);
if(!all.length)return;const here=all.filter(a=>a[0]<8).map(a=>a[1]).sort((a,b)=>a-b),now=s.querySelector('.on'),at=now?here.indexOf(+now.dataset.i):-1;
detail(at<0?all[0][1]:here[(at+1)%here.length])});
document.addEventListener('keydown',e=>{const c=e.target.closest&&e.target.closest('[data-i]');if(c&&e.key==='Enter')detail(+c.dataset.i)});
document.getElementById('story').addEventListener('change',e=>document.querySelectorAll('.story').forEach((s,i)=>s.hidden=i!=e.target.value));
"""


def script(data):
    points = [{k: (round(p[k], 5) if k == "m" else p[k]) for k in ("name", "m", "free", "blocked", "top")} for p in data["points"]]
    first = max(range(len(points)), key=lambda i: data["points"][i]["gain"])
    return "<script>{const POINTS=" + json.dumps(points, ensure_ascii=False).replace("<", "\\u003c") + ";" + JS + f"detail({first})}}</script>"


def static(w, h, body, label):
    """문서에 넣는 그림. 어두운 화면에서도 읽히게 흰 바탕을 깔고 누르기용 속성은 뺀다."""
    font = ' font-family="-apple-system, \'Noto Sans KR\', sans-serif"'
    body = [f'<rect width="{w}" height="{h:.0f}" fill="#fff"/>', *(re.sub(r' (?:class|tabindex|data-i|data-t)="[^"]*"', "", b) for b in body)]
    return svg(w, h, body, label, font) + "\n"


def main(directory, tasks, tokenizer, page, docs):
    from transformers import AutoTokenizer

    data = collect(directory, tasks, AutoTokenizer.from_pretrained(tokenizer))
    for name, draw, label in (("space", triangle, "차단 전후의 확률"), ("margin", margin_map, "로짓 차이와 외국어 확률"), ("after", after_chart, "갈라진 뒤의 외국어 확률")):
        (Path(docs) / f"logit-{name}.svg").write_text(static(*draw(data, 796), label))
    parts = [("확률의 이동", svg(*triangle(data, 796), "차단 전후의 확률") + '<div id="point"></div>'), ("로짓 차이", svg(*margin_map(data, 796), "로짓 차이와 외국어 확률")),
             ("답 따라가기", stories(data)), ("갈라진 뒤의 외국어 확률", svg(*after_chart(data, 796), "갈라진 뒤의 외국어 확률"))]
    Path(page).write_text('<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>차단 전후의 확률</title>'
                          f"<style>body{{max-width:860px;margin:24px auto;padding:0 16px;font-family:system-ui}}svg{{max-width:100%}}{CSS}</style></head><body>"
                          + "".join(f"<h2>{t}</h2>{b}" for t, b in parts) + script(data) + "</body></html>")


if __name__ == "__main__":
    main(*sys.argv[1:])
