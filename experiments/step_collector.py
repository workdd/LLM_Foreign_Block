"""vLLM 단계별 수집기. 차단하기 전 원본 로짓에서 외국어 확률 합, KL, 상위 후보를 기록한다.

엔진에 [StepCollector, BlockerProcessor] 순서로 등록한다. 요청에는 다음 인자를 쓴다.

    extra_args={"collect": "키"}                      기록만 한다
    extra_args={"collect": "키", "force": [ID, ...]}  기록한 뒤 다음 토큰을 정해진 답으로 고정한다
    extra_args={"collect_flush": True}               남은 기록을 파일로 쓴다. 모든 답을 받은 뒤 한 번 보낸다

vLLM 은 penalty 를 먼저 적용하고 이 코드를 부르므로, penalty 를 쓰는 요청은 거부한다.
penalty 를 쓴 답은 force 로 다시 넣어 원본 로짓을 얻는다.
"""

import os
import uuid
from pathlib import Path

import numpy as np
import torch
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

from vllm_logit_processed import BlockerProcessor

DIR_ENV = "STEP_LOG_DIR"
TOP = 20  # 모델 카드의 top_k 와 같아야 추출 확률을 다시 계산할 수 있다
FLUSH_STEPS = 256


class StepCollector(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.blocker = BlockerProcessor(vllm_config, req_states)  # 마스크와 직전 토큰 계산을 함께 쓴다
        self.req_states = req_states
        n, device = req_states.max_num_reqs, req_states.device
        self.keys = [None] * n
        self.enabled = np.zeros(n, dtype=bool)
        self.force = torch.full((n, vllm_config.model_config.max_model_len), -1, dtype=torch.long, device=device)
        self.flush_next = False
        self.buffer = []
        self.directory = Path(os.environ[DIR_ENV])
        self.directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def validate_params(cls, params):
        extra = params.extra_args or {}
        force = extra.get("force")
        if "collect" not in extra:
            if force is not None:
                raise ValueError("force 는 collect 와 함께 써야 합니다")
            return
        if not isinstance(extra["collect"], str) or not extra["collect"]:
            raise ValueError("collect 는 비어 있지 않은 문자열이어야 합니다")
        if params.presence_penalty or params.frequency_penalty or params.repetition_penalty != 1 or params.logit_bias:
            raise ValueError("collect 는 penalty, logit_bias 와 함께 쓸 수 없습니다. 원본 로짓이 아니게 됩니다")
        if force is not None:
            if not force or not all(isinstance(i, int) and i >= 0 for i in force):
                raise ValueError("force 는 토큰 ID 목록이어야 합니다")
            if params.max_tokens != len(force) or not params.ignore_eos:
                raise ValueError("force 에는 max_tokens=len(force), ignore_eos=True 가 필요합니다")

    def add_request(self, req_idx, params):
        extra = params.extra_args or {}
        self.keys[req_idx] = extra.get("collect")
        self.enabled[req_idx] = self.keys[req_idx] is not None
        self.flush_next |= bool(extra.get("collect_flush"))
        self.force[req_idx] = -1
        force = extra.get("force")
        if force:
            self.force[req_idx, : len(force)] = torch.tensor(force, device=self.force.device)
        return bool(self.enabled[req_idx] or extra.get("collect_flush"))

    def apply(self, logits, ctx):
        if self.enabled[ctx.idx_mapping_np].any():
            self._record(logits, ctx)
        if self.flush_next or len(self.buffer) >= FLUSH_STEPS:
            self.flush()
        return logits

    def _record(self, logits, ctx):
        slots = ctx.expanded_idx_mapping.long()
        on = torch.as_tensor(self.enabled, device=logits.device)[slots]
        rows = on.nonzero().squeeze(1)
        slots = slots[rows]
        # 답의 몇 번째 토큰인가. 선점(preemption) 뒤 다시 시작해도 프롬프트 길이는 그대로다.
        step = ctx.pos.long()[rows] + 1 - self.req_states.prompt_len.gpu.to(logits.device).long()[slots]

        mask = self.blocker.mask
        mask.fit(logits.size(-1), logits.device)
        state = mask.state(self.blocker._history(ctx.expanded_idx_mapping.long(), ctx))[rows]
        blocked = mask.blocked[state][:, : logits.size(-1)]
        z = logits[rows].double()
        logp = z.log_softmax(-1)
        p = logp.exp()
        allowed = z.masked_fill(blocked, -torch.inf)
        logq = allowed.log_softmax(-1)
        q = logq.exp()
        top_p, top_id = p.topk(TOP)
        allowed_p, allowed_id = p.masked_fill(blocked, 0).topk(TOP)
        self.buffer.append((
            [self.keys[i] for i in range(len(self.keys))],
            {
                "slot": slots.int(),
                "step": step.int(),
                "mass": (p * blocked).sum(-1),
                "kl": torch.where(blocked, 0, q * (logq - logp)).nan_to_num(0).sum(-1),
                "top_id": top_id.int(),
                "top_p": top_p.float(),
                "top_blocked": blocked.gather(1, top_id),
                "allowed_id": allowed_id.int(),
                "allowed_p": allowed_p.float(),
                # 가장 높은 외국어 로짓과 허용 로짓의 차이. 양수면 외국어가 1순위다.
                "margin": (z.masked_fill(~blocked, -torch.inf).amax(-1) - allowed.amax(-1)).float(),
            },
        ))
        target = self.force[slots, step.clamp(0, self.force.size(1) - 1)]
        forced = target >= 0
        if forced.any():
            r, t = rows[forced], target[forced]
            logits[r] = -torch.inf
            logits[r, t] = 0.0

    def flush(self):
        self.flush_next = False
        if not self.buffer:
            return
        columns = {k: torch.cat([row[k] for _, row in self.buffer]).cpu().numpy() for k in self.buffer[0][1]}
        sizes = [len(row["slot"]) for _, row in self.buffer]
        slots, start, keys = columns.pop("slot"), 0, []
        for (names, _), size in zip(self.buffer, sizes):
            keys += [names[s] for s in slots[start : start + size]]
            start += size
        self.buffer = []
        name = self.directory / f"steps-{uuid.uuid4().hex}"
        with open(f"{name}.tmp", "wb") as f:
            np.savez_compressed(f, key=np.array(keys), **columns)
        os.replace(f"{name}.tmp", f"{name}.npz")  # 쓰다 만 파일이 .npz 로 남지 않게 한다
