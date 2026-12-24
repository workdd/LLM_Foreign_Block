"""KMMLU 와 HRM8K 문항을 한 형식으로 바꾼다.

원본 데이터는 라이선스(KMMLU 는 cc-by-nd-4.0) 때문에 레포에 넣지 않고 정해진 커밋에서 내려받는다.
"""

import random

REVISIONS = {
    "HAERAE-HUB/KMMLU": "d61b3f19e552c576bf5960dd24289763edc36a88",
    "HAERAE-HUB/HRM8K": "c360cabf8d733a82455565358b3dc965aab9ba8d",
}
MAX_TOKENS = {"kmmlu": 400, "hrm8k": 500}


def load(repo, config):
    from datasets import load_dataset

    return [dict(r) for r in load_dataset(repo, config, split="test", revision=REVISIONS[repo])]


def stratified(groups, n, seed=0):
    """과목 크기에 비례해 n개를 뽑는다. 과목마다 최소 한 문항이고 나머지는 소수점이 큰 순서로 채운다."""
    total = sum(map(len, groups.values()))
    quota = {g: n * len(rows) / total for g, rows in groups.items()}
    take = {g: max(1, int(q)) for g, q in quota.items()}
    order = sorted(groups, key=lambda g: (-(quota[g] % 1), g))
    i = 0
    while sum(take.values()) < n:
        take[order[i % len(order)]] += 1
        i += 1
    while sum(take.values()) > n:
        take[max(take, key=lambda g: (take[g], g))] -= 1
    rng = random.Random(seed)
    return [row for g in sorted(groups) for row in rng.sample(groups[g], take[g])]


def kmmlu(row, key):
    options = "\n".join(f"{c}. {row[c]}" for c in "ABCD")
    prompt = (f"다음 문제를 풀고 이유를 짧게 설명한 뒤, 마지막 줄에 '정답: A' 형식으로 A, B, C, D 중 하나를 쓰세요.\n\n"
              f"{row['question']}\n{options}")
    return {"key": key, "task": "kmmlu", "prompt": prompt, "answer": "ABCD"[int(row["answer"]) - 1], "subject": row["Category"]}


def hrm8k(row, key):
    prompt = f"다음 문제를 단계별로 풀고, 마지막 줄에 '정답: 숫자' 형식으로 답을 쓰세요.\n\n{row['question']}"
    return {"key": key, "task": "hrm8k", "prompt": prompt, "answer": float(row["answer"])}


def pool(subjects):
    """1차 실험의 문항 풀. KMMLU 2,000문항과 HRM8K 500문항."""
    rows = {s: load("HAERAE-HUB/KMMLU", s) for s in subjects}
    items = [kmmlu(r, f"kmmlu-{i:04d}") for i, r in enumerate(stratified(rows, 2000))]
    items += [hrm8k(r, f"hrm8k-{i:04d}") for i, r in enumerate(random.Random(0).sample(load("HAERAE-HUB/HRM8K", "GSM8K"), 500))]
    return [{**r, "max_tokens": MAX_TOKENS[r["task"]]} for r in items]
