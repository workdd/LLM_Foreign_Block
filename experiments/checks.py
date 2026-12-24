"""큰 모델을 올리기 전에 하는 확인: 비어 있는 GPU, 차단 동작, 수집기, transformers 기준값과의 차이."""

import gzip
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import engine as E  # noqa: E402
from experiments.leaks import read_prompts, token_flags  # noqa: E402
from experiments.measure import foreign_chars  # noqa: E402
from experiments.step_log import read_steps  # noqa: E402

SMALL = "qwen3.5-0.8b"
GPU_IN_USE_MIB = 2000  # 시작 전에 이보다 많이 쓰고 있으면 다른 작업이 있는 GPU 로 본다
MASS_TOLERANCE = 0.05  # CPU float32 와 GPU bf16 의 외국어 확률 합 차이. 단계의 99%가 이 안에 들어야 한다
# 기준값(transformers float32)과의 차이 p99 가 이 값과 transformers bf16 자체 차이의 두 배 중 큰 쪽을 넘으면 실패
FLOOR = {"mass": 0.01, "margin": 0.25, "logit": 0.25}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def states(mask, ids):
    """각 토큰을 내기 직전의 마스크 상태."""
    state, out = 0, []
    for token in ids:
        out.append(state)
        state = int(mask.next_state[state, token])
    return out


def generate(llm, prompts, **params):
    """[(프롬프트, 추가 인자)] -> (답 목록, 걸린 초). 시간 안에 끝나지 않으면 실패로 처리한다."""
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    thinking = params.pop("thinking", False)
    requests = [(f"{i}", list(E.chat_ids(tokenizer, p, thinking)), SamplingParams(**{**params, **extra})) for i, (p, extra) in enumerate(prompts)]
    start = time.perf_counter()
    done = dict(E.stream(llm.llm_engine, requests))
    if len(done) != len(requests):
        raise TimeoutError("종료 시각이 되어 멈췄습니다")
    return [done[str(i)] for i in range(len(requests))], time.perf_counter() - start


def rescore(llm, answers, steps_dir):
    """답을 강제로 다시 넣고 단계별 값을 읽는다. answers: {키: (프롬프트 ID, 답 ID)}"""
    from vllm import SamplingParams

    requests = [(k, list(p), SamplingParams(temperature=0, max_tokens=len(a), ignore_eos=True, extra_args={"collect": k, "force": list(a)}))
                for k, (p, a) in answers.items()]
    start = time.perf_counter()
    out = dict(E.stream(llm.llm_engine, requests))
    seconds = time.perf_counter() - start
    E.flush_steps(llm.llm_engine)
    steps, missing = read_steps(steps_dir, {k: len(a) for k, (_, a) in answers.items()})
    wrong = [k for k, (_, a) in answers.items() if k not in out or list(out[k].token_ids) != list(a)]
    return steps, missing, wrong, seconds


def reference_answers(tokenizer):
    """0.8B 로 CPU float32 에서 미리 만든 답 12쌍. {키: (프롬프트 ID, 답 ID, 단계별 외국어 확률 합)}"""
    with gzip.open(E.HERE / "reference_answers.json.gz", "rt", encoding="utf-8") as f:
        return {f"ref-{i}": (E.chat_ids(tokenizer, r["prompt"]), r["ids"], r["mass"]) for i, r in enumerate(json.load(f))}


def compare(steps, expected):
    """CPU 에서 구한 외국어 확률 합과 비교한다."""
    gaps = sorted(abs(float(a) - b) for k, masses in expected.items() for a, b in zip(steps[k]["mass"], masses))
    identity = max(abs(float(kl) + math.log1p(-float(m))) for s in steps.values() for kl, m in zip(s["kl"], s["mass"]))
    return {"steps": len(gaps), "median": gaps[len(gaps) // 2], "p99": gaps[int(0.99 * (len(gaps) - 1))], "max": gaps[-1], "kl_identity_max": identity}


def check_blocking(llm, spec, count):
    """한 배치에 차단한 요청과 하지 않은 요청을 섞는다."""
    from blocker_torch import ForeignMask

    prompts = [r["prompt"] for r in read_prompts().values() if r["group"] in ("hanja_expert", "cjr_topic")][:count]
    pairs = [(p, {"extra_args": {"block_foreign": on}, "seed": 0}) for p in prompts for on in (True, False)]
    answers, _ = generate(llm, pairs, max_tokens=200, **spec["answer"])
    tokenizer = llm.get_tokenizer()
    mask = ForeignMask(tokenizer)
    on, off = answers[::2], answers[1::2]
    return {
        "blocked_answers": len(on),
        "blocked_foreign_tokens": sum(len(token_flags(mask, a.token_ids)) for a in on),
        "blocked_foreign_chars": sum(len(foreign_chars(a.text)) for a in on),
        "unblocked_foreign_answers": sum(bool(foreign_chars(a.text)) for a in off),
        "same_answer_pairs": sum(a.token_ids == b.token_ids for a, b in zip(on, off)),
    }


def step_env(out):
    import torch
    import transformers
    import vllm

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    gpus = smi.splitlines()
    used = int(gpus[0].split(",")[2].split()[0])
    if len(gpus) != 1 or used > GPU_IN_USE_MIB:
        raise AssertionError(f"비어 있는 GPU 한 장이 필요합니다: {gpus}")
    x = torch.randn(1000, 1000, device="cuda")
    assert torch.isfinite(x @ x).all()
    return {"gpu": smi, "torch": torch.__version__, "cuda": torch.version.cuda, "vllm": vllm.__version__, "transformers": transformers.__version__}


def step_small(out, exact=False):
    """차단, 수집기, Triton 커널을 작은 모델로 확인한다. CPU 시제품의 값과 비교할 수 있다."""
    name = SMALL
    llm = E.load(name, out / "steps-small", exact=exact)
    v2 = getattr(llm.llm_engine.vllm_config, "use_v2_model_runner", True)  # 0.35 에는 V2 만 있어 속성이 없다
    blocking = check_blocking(llm, E.models()[name], 40)
    saved = reference_answers(llm.get_tokenizer())
    steps, missing, wrong, _ = rescore(llm, {k: (p, a) for k, (p, a, _) in saved.items()}, out / "steps-small")
    if missing or wrong:
        raise AssertionError(f"수집기: 빠진 답 {missing}, 강제한 토큰과 다른 답 {wrong}")
    gap = compare(steps, {k: m for k, (_, _, m) in saved.items()})
    result = {"v2_model_runner": v2, "blocking": blocking, "mass_vs_cpu": gap}
    if not v2 or blocking["blocked_foreign_tokens"] or blocking["blocked_foreign_chars"]:
        raise AssertionError(f"차단이 동작하지 않습니다: {result}")
    if gap["p99"] > MASS_TOLERANCE or gap["kl_identity_max"] > 1e-6:
        raise AssertionError(f"수집한 값이 CPU 시제품과 다릅니다: {result}")
    return result


def measure_like_vllm(logits, blocked, top_id):
    """transformers 로짓 [단계, 어휘]에서 수집기와 같은 값을 구한다. logit 은 vLLM 상위 후보의 1순위 대비 로짓 차이다."""
    import torch

    z = logits.double()
    allowed = z.masked_fill(blocked, -torch.inf).amax(-1)
    picked = z.gather(1, top_id)
    return {"mass": (z.softmax(-1) * blocked).sum(-1), "margin": z.masked_fill(~blocked, -torch.inf).amax(-1) - allowed,
            "logit": (picked - picked[:, :1])[:, :10], "top1": z.argmax(-1)}


def judge(vllm, half, full):
    """vLLM 과 float32 의 차이를 transformers bf16 과 float32 의 차이에 비춰 판정한다. 인자: {값 이름: 배열}"""
    report, ok = {}, True
    for name, floor in FLOOR.items():
        ours, noise = (np.quantile(np.abs(a[name] - full[name]).ravel(), [0.5, 0.99, 1.0]) for a in (vllm, half))
        limit = max(floor, 2 * noise[1])
        report[name] = {"median": float(ours[0]), "p99": float(ours[1]), "max": float(ours[2]), "bf16_p99": float(noise[1]), "limit": float(limit)}
        ok &= bool(ours[1] <= limit)
    report["top1_same"] = float((vllm["top1"] == full["top1"]).mean())
    report["steps"] = len(full["mass"])
    return ok, report


def step_reference(out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from blocker_torch import ForeignMask

    path = E.model_path(SMALL)
    tokenizer = AutoTokenizer.from_pretrained(path)
    saved = reference_answers(tokenizer)
    steps, missing = read_steps(out / "steps-small", {k: len(a) for k, (_, a, _) in saved.items()})
    if missing:
        raise AssertionError(f"수집한 값이 빠졌습니다: {missing}")
    mask, found = ForeignMask(tokenizer), {}
    for name in ("float32", "bfloat16"):
        model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, name)).cuda().eval()
        rows = []
        for key, (prompt, answer, _) in saved.items():
            with torch.inference_mode():
                logits = model(input_ids=torch.tensor([list(prompt) + list(answer)]).cuda(), logits_to_keep=len(answer) + 1).logits[0, :-1]
            mask.fit(logits.size(-1), torch.device("cpu"))
            blocked = mask.blocked[states(mask, answer)][:, : logits.size(-1)].cuda()
            top = torch.as_tensor(steps[key]["top_id"]).long().cuda()
            rows.append({k: v.cpu().numpy() for k, v in measure_like_vllm(logits, blocked, top).items()})
        found[name] = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        del model
        torch.cuda.empty_cache()
    order = list(saved)
    log_p = np.log(np.concatenate([steps[k]["top_p"] for k in order]).astype(float))
    ours = {"mass": np.concatenate([steps[k]["mass"] for k in order]), "margin": np.concatenate([steps[k]["margin"] for k in order]),
            "logit": (log_p - log_p[:, :1])[:, :10], "top1": np.concatenate([steps[k]["top_id"][:, 0] for k in order])}
    ok, report = judge(ours, found["bfloat16"], found["float32"])
    if not ok:
        raise AssertionError(f"vLLM 로짓이 transformers 기준값과 다릅니다: {report}")
    return report
