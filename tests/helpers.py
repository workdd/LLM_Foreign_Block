"""테스트에서 비교 기준으로 쓰는 계산과 가짜 엔진."""

import math
import os
from types import SimpleNamespace


def step_metrics(logits, blocked, top=10):
    """한 단계의 원본 로짓 [어휘]과 차단 마스크 [어휘]로 차단 전후를 비교한다.

    kl 은 두 분포에서 직접 더한 KL(차단 후 || 차단 전)이고, kl_identity 는 -log(1-m) 이다.
    하드 마스크에서는 두 값이 같아야 한다.
    """
    z = logits.double()
    logp = z.log_softmax(-1)
    p = logp.exp()
    logq = z.masked_fill(blocked, -math.inf).log_softmax(-1)
    q = logq.exp()
    mass = p[blocked].sum().item()
    keep = ~blocked
    kl = (q[keep] * (logq[keep] - logp[keep])).sum().item()

    def rows(ids):
        return [[int(i), p[i].item(), q[i].item(), bool(blocked[i])] for i in ids]

    return {
        "mass": mass,
        "kl": kl,
        "kl_identity": -math.log1p(-mass) if mass < 1 else math.inf,
        "top1_blocked": bool(blocked[p.argmax()]),
        "before": rows(p.topk(top).indices),
        "after": rows(q.topk(top).indices),
    }


def sample(logits, seen, noise, blocked=None, temperature=1.0, top_k=20, top_p=1.0, presence_penalty=0.0):
    """vLLM 과 같은 순서로 뽑는다: penalty -> 차단 -> temperature -> top-k -> top-p -> 추출.

    noise 는 Gumbel 잡음이다. 차단 전후 실행에 같은 잡음을 넣어 차이가 차단에서만 나오게 한다.
    """
    z = logits.float() - presence_penalty * seen
    if blocked is not None:
        z = z.masked_fill(blocked, -math.inf)
    if temperature == 0:
        return z.argmax(-1)
    z = z / temperature
    if top_k:
        z = z.masked_fill(z < z.topk(min(top_k, z.size(-1))).values[..., -1:], -math.inf)
    if top_p < 1:
        ordered, index = z.sort(descending=True)
        probs = ordered.softmax(-1)
        drop = probs.cumsum(-1) - probs >= top_p
        z = z.masked_fill(drop.scatter(-1, index, drop), -math.inf)
    return (z + noise).argmax(-1)


class FakeEngine:
    """한 번에 하나씩 끝내는 가짜 LLMEngine."""

    def __init__(self, answer, stop_after=None):
        self.answer, self.queue, self.aborted, self.steps, self.stop_after = answer, [], [], 0, stop_after
        self.vllm_config = SimpleNamespace(use_v2_model_runner=True)

    def add_request(self, key, prompt, params):
        self.queue.append((key, prompt["prompt_token_ids"], params))

    def abort_request(self, keys):
        self.aborted += keys

    def has_unfinished_requests(self):
        return bool(self.queue)

    def step(self):
        self.steps += 1
        if self.stop_after and self.steps > self.stop_after:
            os.environ["NIGHT_END"] = "0"
            return []
        key, ids, params = self.queue.pop(0)
        ids, text = self.answer(key, ids, params)
        return [SimpleNamespace(finished=True, request_id=key, outputs=[SimpleNamespace(token_ids=ids, text=text, finish_reason="stop")])]
