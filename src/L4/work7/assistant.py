"""L4 作业7：课程作业助理的最小可验收系统。

任务：只依据《作业汇总》回答“某讲某作业要求什么”，并给出出处。
基线：TF-IDF 检索 top-5 节 + Qwen3.5-0.8B 单次直答。
改进：同一检索，生成 3 个候选，用规则验证器检查“出处是否存在、答案是否被出处支持”，
      选最高分；全部不通过则拒答“材料未说明”。

运行：
    .venv/Scripts/python.exe src/L4/work7/assistant.py
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DOC_PATH = Path("homework/作业汇总.md")
MODEL_PATH = "G:/Models/HF/Qwen/Qwen3.5-0.8B"
CITATION_RE = re.compile(r"L(\d+)-(\d+)")
REFUSAL_MARKERS = ("材料未说明", "无法确认", "未提供", "没有说明", "不知道", "未提及")


@dataclass
class Section:
    id: str
    title: str
    text: str


def load_sections(path: Path) -> list[Section]:
    sections: list[Section] = []
    lecture = None
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if current:
                sections.append(current)
                current = None
            m = re.match(r"^## (L\d)\s*$", line)
            lecture = m.group(1) if m else None
        elif line.startswith("### "):
            if current:
                sections.append(current)
                current = None
            m = re.match(r"^### 作业(\d+)：(.+)", line)
            if m and lecture:
                current = Section(f"{lecture}-{int(m.group(1))}", m.group(2).strip(), line + "\n")
        elif current is not None:
            current.text += line + "\n"
    if current:
        sections.append(current)
    return sections


class SectionIndex:
    def __init__(self, sections: list[Section]):
        self.sections = sections
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
        self.matrix = self.vectorizer.fit_transform([self._index_text(s) for s in sections])

    @staticmethod
    def _index_text(section: Section) -> str:
        lecture, number = section.id.split("-")
        return f"{section.id} {lecture} 作业{number} {section.title} {section.text}"

    def search(self, query: str, k: int = 5) -> list[Section]:
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = np.argsort(-scores)[:k]
        return [self.sections[i] for i in order]


class Qwen:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", use_kernels=False
        ).eval()

    def generate(self, messages, max_new_tokens=120, temperature=0.0, seed=42):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to("cuda")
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
        answer = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return {
            "answer": answer,
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(gen.shape[0]),
            "latency_s": round(latency, 3),
        }


def build_messages(question: str, sections: list[Section]):
    context = "\n\n".join(f"[{s.id}] {s.title}\n{s.text}" for s in sections)
    system = (
        "你是课程作业助理。只能依据给定材料回答，不得补充材料外的信息。"
        "材料没有说明时，只回答“材料未说明”。回答不超过80字，并在末尾用【出处：Lx-y】标注依据。"
    )
    user = f"材料：\n{context}\n\n问题：{question}\n回答："
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def cited_ids(answer: str) -> list[str]:
    return [f"L{a}-{int(b)}" for a, b in CITATION_RE.findall(answer)]


def norm(text: str) -> str:
    return re.sub(r"[\s，。！？；：、,.!?;:（）()【】\[\]“”‘’—–-]", "", text).lower()


def bigrams(text: str) -> set[str]:
    text = norm(text)
    return {text[i : i + 2] for i in range(max(0, len(text) - 1))}


def support_score(answer: str, section_text: str) -> float:
    a, b = bigrams(answer), bigrams(section_text)
    if not a:
        return 0.0
    return len(a & b) / len(a)


def is_refusal(answer: str) -> bool:
    return any(marker in answer for marker in REFUSAL_MARKERS)


def verify(answer: str, sections: list[Section]):
    ids = cited_ids(answer)
    valid = [s for s in sections if s.id in ids]
    max_support = max((support_score(answer, s.text) for s in valid), default=0.0)
    if is_refusal(answer) and not ids:
        score = 0.9
    elif valid:
        score = 0.5 + 0.4 * max_support
    else:
        score = 0.0
    return {"score": score, "cited": ids, "valid_citations": [s.id for s in valid],
            "support": max_support, "refusal": is_refusal(answer)}


def keyword_recall(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    text = norm(answer).replace("–", "-").replace("—", "-")
    hits = sum(1 for kw in keywords if norm(kw).replace("–", "-").replace("—", "-") in text)
    return hits / len(keywords)


def run_one(qwen: Qwen, index: SectionIndex, item: dict, mode: str):
    sections = index.search(item["question"], k=5)
    messages = build_messages(item["question"], sections)
    if mode == "baseline":
        result = qwen.generate(messages, temperature=0.0)
        result["verification"] = verify(result["answer"], sections)
        result["candidates"] = 1
    else:
        candidates = []
        for i, temperature in enumerate((0.3, 0.7, 1.0)):
            out = qwen.generate(messages, temperature=temperature, seed=42 + i)
            out["verification"] = verify(out["answer"], sections)
            candidates.append(out)
        best = max(candidates, key=lambda c: (c["verification"]["score"], c["verification"]["support"]))
        result = dict(best)
        result["candidates"] = len(candidates)
        result["all_candidates"] = [{"answer": c["answer"], "score": c["verification"]["score"]}
                                    for c in candidates]
        if best["verification"]["score"] < 0.55:
            result["answer"] = "材料未说明。"
            result["verification"] = verify(result["answer"], sections)
    result["retrieved"] = [s.id for s in sections]
    result["citation_hit"] = bool(item["gold_section"] and item["gold_section"] in cited_ids(result["answer"]))
    result["keyword_recall"] = keyword_recall(result["answer"], item.get("keywords", []))
    result["citation_valid"] = bool(result["verification"]["valid_citations"])
    result["refused"] = is_refusal(result["answer"])
    result["success"] = (
        result["citation_hit"] and result["keyword_recall"] >= 0.5
        if item["answerable"] else result["refused"]
    )
    return result


def main() -> None:
    sections = load_sections(DOC_PATH)
    index = SectionIndex(sections)
    print(f"sections={len(sections)}")
    eval_set = json.loads(Path("src/L4/work7/eval_set.json").read_text(encoding="utf-8"))

    retrieval_recall = sum(
        1 for item in eval_set
        if item["gold_section"] is None or item["gold_section"] in [s.id for s in index.search(item["question"], k=5)]
    ) / len(eval_set)
    print(f"retrieval recall@5={retrieval_recall:.3f}")

    qwen = Qwen()
    outputs = {}
    for mode in ("baseline", "improved"):
        rows = []
        for item in eval_set:
            row = run_one(qwen, index, item, mode)
            rows.append({"id": item["id"], "question": item["question"], **row})
            print(f"[{mode}] {item['id']} success={row['success']} cite={row['citation_hit']} "
                  f"kw={row['keyword_recall']:.2f} answer={row['answer'][:60]}")
        answerable = [r for r, item in zip(rows, eval_set) if item["answerable"]]
        unanswerable = [r for r, item in zip(rows, eval_set) if not item["answerable"]]
        outputs[mode] = {
            "rows": rows,
            "summary": {
                "answerable_success": sum(r["success"] for r in answerable) / len(answerable),
                "citation_accuracy": sum(r["citation_hit"] for r in answerable) / len(answerable),
                "keyword_recall": sum(r["keyword_recall"] for r in answerable) / len(answerable),
                "citation_validity": sum(r["citation_valid"] for r in rows) / len(rows),
                "unanswerable_refusal": sum(r["refused"] for r in unanswerable) / len(unanswerable),
                "avg_latency_s": sum(r["latency_s"] for r in rows) / len(rows),
                "avg_input_tokens": sum(r["input_tokens"] for r in rows) / len(rows),
                "avg_output_tokens": sum(r["output_tokens"] for r in rows) / len(rows),
                "avg_candidates": sum(r["candidates"] for r in rows) / len(rows),
            },
        }
        print(f"\n== {mode} summary ==")
        print(json.dumps(outputs[mode]["summary"], ensure_ascii=False, indent=2))

    payload = {"retrieval_recall_at_5": retrieval_recall, "modes": outputs}
    Path("src/L4/work7/results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote src/L4/work7/results.json")


if __name__ == "__main__":
    main()
