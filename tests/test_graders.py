import pytest

from experiments import graders as G
from experiments import tasks as T


@pytest.mark.parametrize("text, answer, correct, parsed", [
    ("이유는 이렇습니다.\n정답: B", "B", True, True),
    ("**정답: (C)**", "C", True, True),
    ("정답은 D입니다.", "D", True, True),
    ("정답: A 라고 생각했지만 다시 보면\n정답: C", "C", True, True),
    (r"따라서 \boxed{A}", "A", True, True),
    ("정답: B", "A", False, True),
    ("정답: Apple", "A", False, False),
    ("모르겠습니다", "A", False, False),
])
def test_kmmlu(text, answer, correct, parsed):
    assert G.kmmlu({"answer": answer}, text) == {"correct": correct, "parsed": parsed}


@pytest.mark.parametrize("text, answer, correct, parsed", [
    ("16 - 3 - 4 = 9, 9 x 2 = 18\n정답: 18", 18.0, True, True),
    ("정답: 1,234,000원", 1234000.0, True, True),
    ("**정답:** $18.00", 18.0, True, True),
    ("정답은 약 2.5입니다", 2.5, True, True),
    ("정답: 3/4", 0.75, True, True),
    ("정답: -7", -7.0, True, True),
    (r"정답: \boxed{42}", 42.0, True, True),
    ("정답: 19", 18.0, False, True),
    ("정답: 5/0", 5.0, False, True),
    ("답은 열여덟입니다", 18.0, False, False),
])
def test_hrm8k(text, answer, correct, parsed):
    assert G.hrm8k({"answer": answer}, text) == {"correct": correct, "parsed": parsed}


def test_stratified_sampling():
    groups = {"a": [("a", i) for i in range(1000)], "b": [("b", i) for i in range(100)], "c": [("c", 0)]}
    picked = T.stratified(groups, 110)
    assert len(picked) == 110 == len(set(picked))
    assert {g: sum(p[0] == g for p in picked) for g in groups} == {"a": 99, "b": 10, "c": 1}
    assert picked == T.stratified(groups, 110)


def test_kmmlu_item_uses_one_based_answers():
    r = {"question": "문제", "A": "가", "B": "나", "C": "다", "D": "라", "answer": 3, "Category": "Law"}
    item = T.kmmlu(r, "k")
    assert item["answer"] == "C" and "C. 다" in item["prompt"]
