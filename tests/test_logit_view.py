"""로짓 그림: 단계 기록 읽기, 문항 글 가리기, 문항 고르기, 갈라진 뒤의 평균, 그림. 모델과 토크나이저 없이 돈다."""

import re
from xml.etree import ElementTree

import numpy as np
import pytest

from experiments import logit_view as V


def save(path, answers):
    """answers: {키: 단계별 외국어 확률}. 0.01 이상인 단계만 후보를 따로 남긴다."""
    mass = np.concatenate([np.asarray(m, dtype=float) for m in answers.values()])
    hot = np.flatnonzero(mass >= 0.01)
    n, h = len(mass), len(hot)
    np.savez(path / "trace-0.npz", keys=np.array(list(answers)), lengths=np.array([len(m) for m in answers.values()]), hot=hot, mass=mass, margin=np.arange(n, dtype=float),
             top_id=np.tile([1, 2], (n, 1)), top_p=np.tile([0.7, 0.2], (n, 1)), top_blocked=np.zeros((n, 2), dtype=bool),
             hot_top_id=np.tile([9, 1], (h, 1)), hot_top_p=np.tile([0.5, 0.4], (h, 1)), hot_top_blocked=np.tile([True, False], (h, 1)),
             hot_allowed_p=np.tile([0.4, 0.05], (h, 1)))


def test_trace_reader_picks_the_step_of_the_right_answer(tmp_path):
    save(tmp_path, {"x": [0, 0.5], "y": [0, 0, 0.3]})
    t = V.Traces(tmp_path)
    assert t.column("y", "mass").tolist() == [0, 0, 0.3] and t.column("y", "margin").tolist() == [2, 3, 4]
    assert t.top("x", 1) == ([[9, 0.5, True], [1, 0.4, False]], 0.4)
    assert t.top("y", 0) == ([[1, 0.7, False], [2, 0.2, False]], 0.7)


def test_question_text_is_hidden_even_with_other_spaces_and_marks():
    parts = [(i, i + 1, t) for i, t in enumerate(["그래서 ", "가나다, ", "라마바사아", "자는 틀립니다"])]
    assert V.hide(parts, "다음 중 가나다 라마-바사아 는?") == {1, 2}
    assert V.hide(parts, "가나다 라마 는?") == set()


def test_pieces_wait_for_whole_characters():
    text = {(1,): "가", (2,): "\ufffd", (2, 3): "나"}
    assert V.pieces([1, 2, 3], lambda ids: text[tuple(ids)]) == [(0, 1, "가"), (1, 3, "나")]


def test_stories_take_the_largest_changes_in_both_directions():
    items, rows, right = [], {}, {}
    for i, (free, blocked) in enumerate([(0, 1), (0, 0.5), (0.5, 1), (1, 0), (1, 0.5), (0.5, 0), (1, 1), (0, 0), (1, 1)]):
        items.append({"item": f"q{i}", "group": "high", "free": free, "blocked": blocked, "gain": blocked - free, "mass": 0.1 + i / 100, "leak_answers": i})
        for s in (0, 1):
            for arm, v in (("free", free), ("blocked", blocked)):
                right[f"q{i}", arm, s] = v == 1 or (v == 0.5 and s == 1)
                rows[f"q{i}/{arm}/{s}", f"q{i}", arm, s] = {"foreign_tokens": [3] if s else []}
    found = [(k, r["item"], s) for k, r, s in V.pick_stories(items, rows, lambda *a: right[a])]
    assert found == [("up", "q0", 0), ("up", "q2", 0), ("up", "q1", 1), ("down", "q3", 0), ("down", "q5", 1), ("down", "q4", 0), ("same", "q8", 1), ("same", "q7", 1)]


def test_after_averages_inside_each_item_first(tmp_path):
    save(tmp_path, {"a/free/0": [0.5, 0.2, 0.2], "a/free/1": [0.5, 0.4], "a/blocked/0": [0.5, 0.1], "a/blocked/1": [0.5, 0.1], "b/free/0": [0.5, 0.1], "b/blocked/0": [0.5, 0.1]})
    t = V.Traces(tmp_path)
    rows = {(k, *k.split("/")[:2], int(k[-1])): {} for k in t.where}
    out = V.after([{"item": i, "group": "high"} for i in "ab"], rows, t, draws=50)
    assert len(out) == 2 and out[1]["items"] == 2 and out[1]["free_answers"] == 3
    assert out[1]["free"][0] == pytest.approx(0.2) and out[1]["gap"][0] == pytest.approx(-0.1)


def view():
    point = {"name": "시험", "group": "high", "margin": 1.0, "free": 0.5, "top": [["</script>", 0.6, True], ["가", 0.3, False]]}
    grid = np.zeros((len(V.MARGINS) - 1, len(V.ODDS) - 1), dtype=int)
    grid[10, 10], grid[11, 11] = 1, 1000
    arm = {"ok": True, "cut": False, "tokens": [["가", 0.6, 0], [None, 0, 0], ["<b>", 0, 0]]}
    row = {"free": [0.02, 0.01, 0.03], "blocked": [0.01, 0.005, 0.02], "free_answers": 9, "blocked_answers": 8}
    return {"points": [{**point, "m": 0.6, "allowed": 0.3, "gain": g, "blocked": 0.5 + g} for g in (0.5, 0, -0.5)], "grid": grid.tolist(), "steps": 1001, "foreign_first": 1,
            "after": [{**row, "from": a, "to": b} for a, b in ((0, 0), (1, 20), (21, 40))],
            "stories": [{"kind": "up", "name": "시험", "free": 0.5, "blocked": 1, "m": 0.6, "round": 1, "start": 1, "prefix": [["나", 0, 0]], "arms": {"free": arm, "blocked": arm}}]}


@pytest.mark.parametrize("width", [340, 796])
def test_figures_are_valid_and_stay_inside(width):
    for draw in (V.triangle, V.margin_map, V.after_chart):
        w, h, body = draw(view(), width)
        root = ElementTree.fromstring(V.svg(w, h, body, "그림"))
        for e in root.iter():
            for name, limit in (("x", w), ("cx", w), ("x1", w), ("x2", w), ("y", h), ("cy", h), ("y1", h), ("y2", h)):
                assert -1 <= float(e.get(name, 0)) <= limit + 1, (draw.__name__, e.attrib)


def test_blocked_point_lands_on_the_bottom_edge():
    _, _, body = V.triangle(view(), 796)
    corner = re.findall(r"[ML]([\d.]+) ([\d.]+)", body[0])
    lines = [ElementTree.fromstring(b) for b in body if "stroke-opacity" in b]
    assert len(lines) == 3 and all(float(e.get("y2")) == pytest.approx(float(corner[1][1]), abs=0.2) for e in lines)
    left, right = float(corner[1][0]), float(corner[2][0])
    assert float(lines[0].get("x2")) == pytest.approx(left + (right - left) * 0.25, abs=0.2)  # 허용 0.3 / 0.4 = 75%


def test_document_figures_have_a_background_and_no_page_attributes():
    for draw in (V.triangle, V.margin_map, V.after_chart):
        text = V.static(*draw(view(), 796), "그림")
        ElementTree.fromstring(text)
        assert 'fill="#fff"/>' in text[:500] and "data-t" not in text and "tabindex" not in text


def test_page_escapes_answers_and_hides_question_text():
    assert "</script>" not in V.script(view())[:-9]
    page = V.stories(view())
    assert "<b>차단" in page and "&lt;b&gt;" in page and "[문항과 같은 글]" in page
