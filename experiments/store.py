"""끝난 답을 한 줄씩 바로 디스크에 쓰고, 다시 시작하면 끝난 것을 건너뛰는 JSONL 저장소."""

import json
import os
from pathlib import Path


class Store:
    def __init__(self, path, meta):
        """meta 는 모델 커밋, 생성 설정 등이다. 이미 있는 파일과 다르면 섞지 않고 멈춘다."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []
        lines = self.path.read_bytes().splitlines(keepends=True) if self.path.exists() else []
        if lines and not lines[-1].endswith(b"\n"):  # 쓰는 도중 꺼져 잘린 마지막 줄
            lines.pop()
            with self.path.open("r+b") as f:
                f.truncate(sum(map(len, lines)))
        if lines:
            saved = json.loads(lines[0])["meta"]
            if saved != json.loads(json.dumps(meta)):
                raise ValueError(f"{self.path}: 설정이 다른 결과가 이미 있습니다. 다른 --out 을 쓰세요")
            self.rows = [json.loads(line) for line in lines[1:]]
        self.file = self.path.open("ab")
        if not lines:
            self._write({"meta": meta})
        self.done = {r["key"] for r in self.rows}

    def _write(self, row):
        self.file.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
        self.file.flush()
        os.fsync(self.file.fileno())

    def add(self, row):
        self._write(row)
        self.rows.append(row)
        self.done.add(row["key"])
