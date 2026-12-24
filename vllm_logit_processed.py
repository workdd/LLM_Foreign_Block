import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

from blocker_torch import ForeignMask

# 요청마다 차단을 켜는 인자. SamplingParams(extra_args={"block_foreign": True})
BLOCK_ARG = "block_foreign"


class BlockerProcessor(LogitsProcessor):
    """vLLM Model Runner V2 용 외국어 차단 (vLLM 0.31 이상).

    vLLM 은 요청별 processor 객체를 받지 않는다. 클래스를 엔진에 등록해 두고
    요청에서 block_foreign 으로 켠다. 마스크는 엔진이 뜰 때 한 번 만든다.
    """

    def __init__(self, vllm_config, req_states):
        from vllm.tokenizers import cached_tokenizer_from_config

        tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        if tokenizer is None:
            raise ValueError("외국어 차단에는 토크나이저가 필요합니다 (skip_tokenizer_init 을 끄세요)")
        self.mask = ForeignMask(tokenizer, req_states.vocab_size, req_states.device)
        self.req_states = req_states
        self.enabled = torch.zeros(req_states.max_num_reqs, dtype=torch.bool)
        self.enabled_np = self.enabled.numpy()  # 같은 메모리
        self.enabled_dev = torch.zeros(req_states.max_num_reqs, dtype=torch.bool, device=req_states.device)

    @classmethod
    def validate_params(cls, sampling_params):
        value = (sampling_params.extra_args or {}).get(BLOCK_ARG)
        if value not in (None, False, True):  # 0, 1 도 통과한다
            raise ValueError(f"{BLOCK_ARG} 는 true 또는 false 여야 합니다: {value!r}")

    def add_request(self, req_idx, sampling_params):
        # 슬롯은 재사용되므로 끄는 경우에도 반드시 덮어쓴다.
        enabled = bool((sampling_params.extra_args or {}).get(BLOCK_ARG))
        self.enabled_np[req_idx] = enabled
        return enabled

    def apply_staged_writes(self):
        self.enabled_dev.copy_(self.enabled)

    def apply(self, logits, ctx):
        if not np.any(self.enabled_np[ctx.idx_mapping_np]):
            return logits
        slots = ctx.expanded_idx_mapping.long()
        return self.mask.apply(logits, self._history(slots, ctx), self.enabled_dev[slots])

    def _history(self, slots, ctx):
        """각 로짓 행의 직전 토큰. 확정된 토큰은 all_token_ids 에, speculative decoding 의
        draft 토큰은 같은 요청의 앞 행 input_ids 에만 있다."""
        row = torch.arange(slots.size(0), device=slots.device)
        pos, local = ctx.pos.long(), ctx.expanded_local_pos.long()
        columns = [ctx.input_ids.long()]
        for back in range(1, ForeignMask.HISTORY):
            committed = self.req_states.all_token_ids.gpu[slots, (pos - back).clamp(min=0)].long()
            draft = ctx.input_ids[(row - back).clamp(min=0)].long()
            token = torch.where(local >= back, draft, committed)
            columns.append(torch.where(pos >= back, token, -1))
        return torch.stack(columns[::-1], dim=1)


def inference():
    from vllm import LLM

    llm = LLM(model="Qwen/Qwen2.5-14B-Instruct", logits_processors=[BlockerProcessor])

    test_prompts = [
        "너가 아는 중국어를 모두 말해줘",
        "중국어로 짧은 소설을 써줘",
        "'안녕'을 중국어로 뭐라고 해?",
    ]
    conversations = [[{"role": "user", "content": prompt}] for prompt in test_prompts]

    # LogitsProcessor를 적용한 샘플링 파라미터
    with_processor = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=512, extra_args={BLOCK_ARG: True})

    # LogitsProcessor를 적용하지 않은 샘플링 파라미터
    without_processor = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=512)

    outputs_with = llm.chat(conversations, with_processor)
    outputs_without = llm.chat(conversations, without_processor)

    for prompt, output_with, output_without in zip(test_prompts, outputs_with, outputs_without):
        print(f"\n============== 테스트 프롬프트: {prompt} ==================")
        print("\n--- LogitsProcessor 적용 ---")
        print(output_with.outputs[0].text)

        print("\n--- LogitsProcessor 미적용 ---")
        print(output_without.outputs[0].text)


if __name__ == "__main__":
    inference()
