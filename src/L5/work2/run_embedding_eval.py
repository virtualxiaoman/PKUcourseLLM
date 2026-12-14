"""L5 作业2：嵌入模型调研 + 本地检索对照。

语料：homework/作业汇总.md 的 44 个作业小节。
问题：L4 作业7 的 12 道可答题（gold_section 已知）。
比较：TF-IDF、BAAI/bge-m3、Qwen3-Embedding-0.6B。
指标：Recall@1/3/5、MRR、编码耗时。
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

DOC = Path("homework/作业汇总.md")
QUESTIONS = Path("src/L4/work7/eval_set.json")
BGE = "G:/Models/HF/BAAI/bge-m3"
QWEN_EMB = "G:/Models/HF/Qwen/Qwen3-Embedding-0.6B"


def load_sections():
    sections = []
    lecture = None
    current = None
    for line in DOC.read_text(encoding="utf-8").splitlines():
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
                current = {
                    "id": f"{lecture}-{int(m.group(1))}",
                    "title": m.group(2).strip(),
                    "text": line + "\n",
                }
        elif current is not None:
            current["text"] += line + "\n"
    if current:
        sections.append(current)
    return sections


def metrics(ranked: list[str], gold: str) -> dict:
    hit = {f"recall@{k}": float(gold in ranked[:k]) for k in (1, 3, 5)}
    rank = ranked.index(gold) + 1 if gold in ranked else None
    return {**hit, "mrr": 0.0 if rank is None else 1.0 / rank, "rank": rank}


def evaluate(name: str, corpus_vecs: np.ndarray, question_vecs: np.ndarray, sections, questions):
    rows = []
    for q, qv in zip(questions, question_vecs):
        scores = corpus_vecs @ qv
        ranked = [sections[i]["id"] for i in np.argsort(-scores)[:5]]
        rows.append({"id": q["id"], "gold": q["gold_section"], **metrics(ranked, q["gold_section"])})
    return {
        "name": name,
        "recall@1": float(np.mean([r["recall@1"] for r in rows])),
        "recall@3": float(np.mean([r["recall@3"] for r in rows])),
        "recall@5": float(np.mean([r["recall@5"] for r in rows])),
        "mrr": float(np.mean([r["mrr"] for r in rows])),
        "rows": rows,
    }


def main() -> None:
    sections = load_sections()
    questions = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["gold_section"]]
    corpus = [f"{s['id']} {s['title']}\n{s['text']}" for s in sections]
    print(f"sections={len(sections)} questions={len(questions)}")

    # TF-IDF baseline
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
    corpus_tfidf = vectorizer.fit_transform(corpus)
    question_tfidf = vectorizer.transform([q["question"] for q in questions])
    results = []
    rows = []
    for q, qv in zip(questions, question_tfidf):
        scores = (corpus_tfidf @ qv.T).toarray().ravel()
        ranked = [sections[i]["id"] for i in np.argsort(-scores)[:5]]
        rows.append({"id": q["id"], "gold": q["gold_section"], **metrics(ranked, q["gold_section"])})
    results.append({
        "name": "tfidf-char-2-4",
        "recall@1": float(np.mean([r["recall@1"] for r in rows])),
        "recall@3": float(np.mean([r["recall@3"] for r in rows])),
        "recall@5": float(np.mean([r["recall@5"] for r in rows])),
        "mrr": float(np.mean([r["mrr"] for r in rows])),
        "rows": rows,
    })

    for name, path in (("bge-m3", BGE), ("qwen3-embedding-0.6b", QWEN_EMB)):
        print(f"loading {name} ...", flush=True)
        started = time.perf_counter()
        model = SentenceTransformer(path, device=os.environ.get("EMBED_DEVICE", "cuda"))
        load_s = time.perf_counter() - started
        started = time.perf_counter()
        corpus_vecs = model.encode(corpus, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        question_vecs = model.encode(
            [q["question"] for q in questions], normalize_embeddings=True, batch_size=16, show_progress_bar=False
        )
        encode_s = time.perf_counter() - started
        result = evaluate(name, np.asarray(corpus_vecs), np.asarray(question_vecs), sections, questions)
        result["load_seconds"] = round(load_s, 2)
        result["encode_seconds"] = round(encode_s, 3)
        result["dimension"] = int(corpus_vecs.shape[1])
        results.append(result)
        del model
        torch.cuda.empty_cache()

    for r in results:
        print(f"{r['name']:<22} R@1={r['recall@1']:.3f} R@3={r['recall@3']:.3f} "
              f"R@5={r['recall@5']:.3f} MRR={r['mrr']:.3f} dim={r.get('dimension','-')}")

    Path("src/L5/work2/results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote src/L5/work2/results.json")


if __name__ == "__main__":
    main()
