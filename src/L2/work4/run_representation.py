"""L2 作业4：Gensim 表示学习 + FastText 文本分类。

自选标签：用人民日报 1998-01 的版次（doc id 中间两位）作为弱标签。
分类数量由少到多：
- binary: 第 1 版 vs 其他
- 3class: 1-4 版 / 5-8 版 / 9-12 版
- 6class: 每两版一组

比较四种表示：
1) TF-IDF 1-2 gram + LogisticRegression（稀疏基线）
2) Word2Vec 平均词向量 + LogisticRegression
3) FastText 平均词向量 + LogisticRegression（可处理 OOV）
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from gensim.models import FastText, Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_docs(path: str) -> list[dict]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        obj = json.loads(line)
        grouped[obj["doc"]].append(obj["text"])
    docs = []
    for doc, sentences in grouped.items():
        page = int(doc.split("-")[1])
        docs.append({"doc": doc, "page": page, "text": " ".join(sentences)})
    return docs


def label_of(page: int, scheme: str) -> int:
    if scheme == "binary":
        return int(page == 1)
    if scheme == "3class":
        return 0 if page <= 4 else (1 if page <= 8 else 2)
    if scheme == "6class":
        return (page - 1) // 2
    raise ValueError(scheme)


def split_docs(docs: list[dict], seed: int = 42):
    shuffled = docs[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.8)
    n_dev = int(n * 0.9)
    return shuffled[:n_train], shuffled[n_train:n_dev], shuffled[n_dev:]


def train_vectors(train_docs: list[dict]):
    sentences = [doc["text"].split() for doc in train_docs]
    timings = {}

    t0 = time.perf_counter()
    w2v = Word2Vec(
        sentences=sentences, vector_size=100, window=5, min_count=5,
        workers=4, epochs=5, seed=42,
    )
    timings["word2vec_seconds"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    ft = FastText(
        sentences=sentences, vector_size=100, window=5, min_count=5,
        workers=4, epochs=5, seed=42, min_n=3, max_n=6,
    )
    timings["fasttext_seconds"] = round(time.perf_counter() - t0, 2)
    return w2v, ft, timings


def doc_vector(model, tokens: list[str], fasttext: bool) -> np.ndarray:
    vecs = []
    for token in tokens:
        try:
            if fasttext:
                vecs.append(model.wv.get_vector(token, norm=False))
            else:
                vecs.append(model.wv[token])
        except KeyError:
            continue
    if not vecs:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0)


def dense_matrix(model, docs: list[dict], fasttext: bool) -> np.ndarray:
    return np.vstack([doc_vector(model, doc["text"].split(), fasttext) for doc in docs])


def fit_logreg(x_train, y_train, x_dev, y_dev, x_test, y_test):
    best = None
    for c in (0.1, 1.0, 10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        clf.fit(x_train, y_train)
        dev_f1 = f1_score(y_dev, clf.predict(x_dev), average="macro", zero_division=0)
        if best is None or dev_f1 > best[0]:
            best = (dev_f1, c, clf)
    dev_f1, c, clf = best
    pred = clf.predict(x_test)
    return {
        "C": c,
        "dev_macro_f1": float(dev_f1),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }


def tfidf_baseline(train_docs, y_train, dev_docs, y_dev, test_docs, y_test):
    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        tokenizer=str.split, lowercase=False, ngram_range=(1, 2),
        min_df=2, max_features=50000,
    )
    x_train = vectorizer.fit_transform([d["text"] for d in train_docs])
    x_dev = vectorizer.transform([d["text"] for d in dev_docs])
    x_test = vectorizer.transform([d["text"] for d in test_docs])
    best = None
    for c in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=2000)
        clf.fit(x_train, y_train)
        dev_f1 = f1_score(y_dev, clf.predict(x_dev), average="macro", zero_division=0)
        if best is None or dev_f1 > best[0]:
            best = (dev_f1, c, clf)
    dev_f1, c, clf = best
    pred = clf.predict(x_test)
    return {
        "C": c,
        "features": int(x_train.shape[1]),
        "dev_macro_f1": float(dev_f1),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "fit_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    docs = load_docs("data/rmrb1998_clean/word/1998-01.jsonl")
    train_docs, dev_docs, test_docs = split_docs(docs)
    print(f"docs: train={len(train_docs)} dev={len(dev_docs)} test={len(test_docs)}")

    w2v, ft, timings = train_vectors(train_docs)
    print("vector timings:", timings, "w2v vocab", len(w2v.wv), "ft vocab", len(ft.wv))
    oov = "不存在的词"
    print("FastText OOV vector norm:", float(np.linalg.norm(ft.wv.get_vector(oov, norm=False))))

    w2v_train = dense_matrix(w2v, train_docs, fasttext=False)
    w2v_dev = dense_matrix(w2v, dev_docs, fasttext=False)
    w2v_test = dense_matrix(w2v, test_docs, fasttext=False)
    ft_train = dense_matrix(ft, train_docs, fasttext=True)
    ft_dev = dense_matrix(ft, dev_docs, fasttext=True)
    ft_test = dense_matrix(ft, test_docs, fasttext=True)

    results = {"data": {"documents": len(docs), "train": len(train_docs),
                        "dev": len(dev_docs), "test": len(test_docs)},
               "vector_timings": timings, "schemes": {}}

    for scheme in ("binary", "3class", "6class"):
        y_train = np.array([label_of(d["page"], scheme) for d in train_docs])
        y_dev = np.array([label_of(d["page"], scheme) for d in dev_docs])
        y_test = np.array([label_of(d["page"], scheme) for d in test_docs])
        print(f"\n=== {scheme}: train label counts {np.bincount(y_train).tolist()} ===")
        scheme_result = {}
        scheme_result["tfidf"] = tfidf_baseline(train_docs, y_train, dev_docs, y_dev, test_docs, y_test)
        scheme_result["word2vec_avg"] = fit_logreg(w2v_train, y_train, w2v_dev, y_dev, w2v_test, y_test)
        scheme_result["fasttext_avg"] = fit_logreg(ft_train, y_train, ft_dev, y_dev, ft_test, y_test)
        for name, r in scheme_result.items():
            print(f"  {name:<13} test_acc={r['test_accuracy']:.4f} test_macro_f1={r['test_macro_f1']:.4f}")
        results["schemes"][scheme] = scheme_result

    out = Path("src/L2/work4/results.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
