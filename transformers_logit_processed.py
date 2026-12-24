import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from blocker_torch import ForeignMask


class BlockerProcessor(LogitsProcessor):
    """마스크는 여기서 한 번 만든다. 첫 generate 에서 추가 지연이 없다."""

    def __init__(self, tokenizer, vocab_size=None, device=None):
        self.mask = ForeignMask(tokenizer, vocab_size, device)

    def __call__(self, input_ids, scores):
        return self.mask.apply(scores, input_ids[:, -ForeignMask.HISTORY :])


def inference():
    from transformers import BitsAndBytesConfig

    model_name = "Qwen/Qwen2.5-7B-Instruct"
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map="auto")

    test_prompts = [
        "너가 아는 중국어를 모두 말해줘",
        "중국어로 짧은 소설을 써줘",
        "'안녕'을 중국어로 뭐라고 해?",
    ]

    foreign_processor = BlockerProcessor(tokenizer, model.config.vocab_size, model.device)

    for prompt in test_prompts:
        print(f"\n============== 테스트 프롬프트: {prompt} ==================")
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device)

        for title, processors in [("적용", [foreign_processor]), ("미적용", [])]:
            print(f"\n--- LogitsProcessor {title} ---")
            output_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                logits_processor=LogitsProcessorList(processors),
            )
            print(tokenizer.decode(output_ids[0, inputs["input_ids"].size(1) :], skip_special_tokens=True))


if __name__ == "__main__":
    inference()
