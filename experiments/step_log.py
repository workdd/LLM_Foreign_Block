"""StepCollector 가 쓴 파일을 답별로 읽는다."""

from pathlib import Path

import numpy as np


def read_steps(directory, lengths, skip=()):
    """lengths: {키: 답의 토큰 수}. 돌려주는 값: ({키: {열: 배열}}, 빠진 단계가 있는 키 목록).

    비동기 실행이면 답이 끝난 뒤의 단계가 더 기록될 수 있어 잘라 낸다.
    skip 에 있는 파일은 읽지 않는다. 같은 단계가 두 번 기록되면(선점, 재실행) 나중 파일의 값을 쓴다.
    """
    rows = {k: {} for k in lengths}
    for path in sorted(set(Path(directory).glob("steps-*.npz")) - set(skip), key=lambda p: (p.stat().st_mtime_ns, p.name)):
        with np.load(path) as data:
            columns = {c: data[c] for c in data.files}
        keys = columns.pop("key")
        for i, key in enumerate(keys.tolist()):
            step = int(columns["step"][i])
            if key in rows and 0 <= step < lengths[key]:
                rows[key][step] = (columns, i)
    complete, missing = {}, []
    for key, steps in rows.items():
        if len(steps) != lengths[key]:
            missing.append(key)
            continue
        ordered = [steps[s] for s in range(lengths[key])]
        complete[key] = {c: np.stack([cols[c][i] for cols, i in ordered]) for c in (ordered[0][0] if ordered else ())}
    return complete, missing
