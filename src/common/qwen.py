"""共享的 Qwen3.5-0.8B 文本生成封装（只读加载 G 盘模型）。"""

from __future__ import annotations

import os
import time

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

QWEN_PATH = "G:/Models/HF/Qwen/Qwen3.5-0.8B"


class QwenText:
    def __init__(self, model_path: str = QWEN_PATH, device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map=device, use_kernels=False
        ).eval()

    def chat(self, messages, max_new_tokens: int = 160, temperature: float = 0.0, seed: int = 42):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        torch.manual_seed(seed)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id)
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            kwargs.update(do_sample=False)
        started = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, **kwargs)
        latency = time.perf_counter() - started
        gen = out[0, inputs["input_ids"].shape[1] :]
        return {
            "answer": self.tokenizer.decode(gen, skip_special_tokens=True).strip(),
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(gen.shape[0]),
            "latency_s": round(latency, 3),
        }

    @staticmethod
    def user(content: str):
        return [{"role": "user", "content": content}]
