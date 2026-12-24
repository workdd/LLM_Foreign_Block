"""KMMLU 와 HRM8K 채점기.

채점 결과는 {"correct": bool, "parsed": bool} 이다. parsed 가 False 면 정답 표기를 찾지 못한 것으로, 오답으로 세되 따로 적는다.
"""

import math
import re

NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?"


def result(correct, parsed=True):
    return {"correct": bool(correct), "parsed": bool(parsed)}


def _last(pattern, text):
    found = re.findall(pattern, text)
    return found[-1] if found else None


def kmmlu(item, text):
    plain = text.replace("*", "")
    choice = _last(r"정답(?:은|:|：|\s)*\s*[\(\[]?([A-D])(?![A-Za-z])", plain) or _last(r"\\boxed\{(?:\\text\{)?([A-D])\b", plain)
    return result(choice == item["answer"], choice)


def _number(s):
    s = s.replace(",", "").replace(" ", "")
    if "/" in s:
        a, b = s.split("/")
        return float(a) / float(b) if float(b) else math.nan
    return float(s)


def hrm8k(item, text):
    plain = text.replace("*", "").replace("$", "").replace("₩", "").replace("−", "-")
    boxed = re.sub(r"\\boxed\{([^{}]*)\}", r"정답: \1", plain)
    found = _last(rf"정답(?:은|:|：|\s)*\s*(?:약\s*)?({NUMBER})", boxed)
    if found is None:
        return result(False, False)
    return result(math.isclose(_number(found), item["answer"], rel_tol=1e-6, abs_tol=1e-6))


def grade(item, text):
    return {"kmmlu": kmmlu, "hrm8k": hrm8k}[item["task"]](item, text)
