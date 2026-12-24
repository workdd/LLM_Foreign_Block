"""vLLM 실행 공통 부분. vLLM 은 함수 안에서만 불러온다."""

import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROCESSORS = ["experiments.step_collector:StepCollector", "vllm_logit_processed:BlockerProcessor"]


def models():
    return json.loads((HERE / "models.json").read_text())


def model_path(name):
    """가중치는 미리 받아 둔다. 실행 중에는 내려받지 않는다."""
    path = Path(os.environ.get("MODEL_DIR", "models")) / name
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{path}: 가중치가 없습니다. docs/experiments.md 09절의 준비 절차를 보세요")
    index = path / "model.safetensors.index.json"
    if index.exists():
        lost = {f for f in json.loads(index.read_text())["weight_map"].values() if not (path / f).exists()}
        if lost:
            raise FileNotFoundError(f"{path}: 가중치 파일 {len(lost)}개가 없습니다")
    elif not list(path.glob("*.safetensors")):
        raise FileNotFoundError(f"{path}: safetensors 파일이 없습니다")
    return str(path)


def load(name, steps_dir, max_num_seqs=16, exact=False):
    """exact 는 요청을 하나씩 처리하고 프리픽스 캐시를 꺼서, 같은 요청의 로짓이 배치 구성에 따라 달라지지 않게 한다."""
    os.environ["STEP_LOG_DIR"] = str(steps_dir)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from vllm import LLM

    spec = models()[name]
    extra = {}
    if exact:
        max_num_seqs, extra["enable_prefix_caching"] = 1, False
    if spec.get("think_end"):
        extra["reasoning_config"] = {"reasoning_parser": "qwen3", "reasoning_end_str": spec["think_end"]}
    if spec.get("multimodal"):
        extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    return LLM(
        model=model_path(name), logits_processors=PROCESSORS, max_model_len=4096, max_num_seqs=max_num_seqs,
        gpu_memory_utilization=spec.get("gpu_memory", 0.9), generation_config="vllm", seed=0, **extra,
    )


def chat_ids(tokenizer, prompt, thinking=False):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=thinking,
        tokenize=True, return_dict=True,
    )["input_ids"]


def remaining():
    """정해진 종료 시각까지 남은 초. NIGHT_END 가 없으면 제한이 없다."""
    return float(os.environ.get("NIGHT_END", "inf")) - time.time()


def stream(engine, requests, margin=0):
    """(키, 프롬프트 토큰, SamplingParams) 목록을 실행하고 끝난 답부터 돌려준다.

    종료 시각 margin 초 전에 남은 요청을 취소하고 멈춘다.
    """
    waiting = set()
    if remaining() <= margin:
        return
    for key, ids, params in requests:
        engine.add_request(key, {"prompt_token_ids": ids}, params)
        waiting.add(key)
    while waiting:
        if remaining() <= margin:
            engine.abort_request(sorted(waiting))
            return
        for out in engine.step():
            if out.finished and out.request_id in waiting:
                waiting.discard(out.request_id)
                yield out.request_id, out.outputs[0]


def flush_steps(engine):
    """수집기에 남은 기록을 파일로 쓴다."""
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=1, extra_args={"collect_flush": True})
    engine.add_request("collect-flush", {"prompt_token_ids": [1]}, params)
    while engine.has_unfinished_requests():
        engine.step()
