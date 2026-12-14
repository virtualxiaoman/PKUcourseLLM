"""可复用的 n-gram 语言模型：JM 插值与插值 Kneser-Ney。

设计目标：
- 计数只构建一次，可在 JM / KN 之间切换，便于对照与消融；
- 词级与字级共用同一套接口；
- 训练、困惑度、生成、模型统计都从同一对象读取，避免多套脚本口径不一致。

约定：
- 每个句子前补 order-1 个 <s>，句尾补 </s>；
- <s> 只作为上下文，不作为预测目标；
- 测试集 OOV 统一映射为 <unk>。
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field


def estimate_discount(counts: Counter) -> float:
    """用 count-of-counts 估计绝对折扣 D = n1 / (n1 + 2 n2)，并裁剪到 [0.1, 0.9]。"""
    n1 = sum(1 for v in counts.values() if v == 1)
    n2 = sum(1 for v in counts.values() if v == 2)
    denom = n1 + 2 * n2
    if denom == 0:
        return 0.75
    return min(0.9, max(0.1, n1 / denom))


@dataclass
class ModelStats:
    level: str
    order: int
    vocab_size: int
    sentences: int
    tokens: int
    counts: dict[int, int] = field(default_factory=dict)
    discounts: dict[str, float] = field(default_factory=dict)
    fit_seconds: float = 0.0


class NGramLM:
    def __init__(
        self,
        order: int = 3,
        level: str = "word",
        min_count: int = 1,
        jm_lambda: float = 0.75,
        alpha: float = 0.1,
        build_index: bool = False,
    ):
        assert level in {"word", "char"}
        assert order >= 1
        self.order = order
        self.level = level
        self.min_count = min_count
        self.jm_lambda = jm_lambda
        self.alpha = alpha
        self.build_index = build_index
        self.smoothing = "kn"

        self.vocab: list[str] = []
        self.vocab_set: set[str] = set()
        self.max_word_len = 1
        self.counts: list[Counter] = [Counter() for _ in range(order + 1)]
        self.context_totals: list[Counter] = [Counter() for _ in range(order + 1)]
        self.context_types: list[Counter] = [Counter() for _ in range(order + 1)]
        self.index: list[dict[tuple, list[str]]] = [dict() for _ in range(order + 1)]

        self.kn_counts: list[Counter] = [Counter() for _ in range(order + 1)]
        self.kn_context_totals: list[Counter] = [Counter() for _ in range(order + 1)]
        self.kn_context_types: list[Counter] = [Counter() for _ in range(order + 1)]
        self.raw_discounts: dict[int, float] = {}
        self.kn_discounts: dict[int, float] = {}
        self.unigram_probs: dict[str, float] = {}
        self.stats: ModelStats | None = None
        self.fit_seconds = 0.0

    # ---------- 训练 ----------

    def _tokenize(self, text: str) -> list[str]:
        if self.level == "word":
            return text.split()
        return list(text.replace(" ", ""))

    def fit(self, sentences: list[str]) -> ModelStats:
        start = time.perf_counter()
        tokenized = [self._tokenize(s) for s in sentences]

        raw_vocab = Counter()
        for tokens in tokenized:
            raw_vocab.update(tokens)
        for token, count in list(raw_vocab.items()):
            if count < self.min_count:
                raw_vocab["<unk>"] += count
                del raw_vocab[token]
        for special in ("<unk>", "<s>", "</s>"):
            raw_vocab.setdefault(special, 0)
        self.vocab = sorted(raw_vocab)
        self.vocab_set = set(self.vocab)
        self.max_word_len = max((len(w) for w in self.vocab if w not in {"<unk>", "<s>", "</s>"}), default=1)

        pad = ["<s>"] * (self.order - 1)
        for tokens in tokenized:
            mapped = [t if t in self.vocab_set else "<unk>" for t in tokens]
            padded = pad + mapped + ["</s>"]
            self._count_sentence(padded)

        self._build_kn_counts()
        self._prepare_probabilities()

        self.fit_seconds = time.perf_counter() - start
        self.stats = ModelStats(
            level=self.level,
            order=self.order,
            vocab_size=len(self.vocab),
            sentences=len(sentences),
            tokens=sum(len(t) for t in tokenized),
            counts={n: len(self.counts[n]) for n in range(1, self.order + 1)},
            discounts={f"raw_{n}": d for n, d in self.raw_discounts.items()}
            | {f"kn_{n}": d for n, d in self.kn_discounts.items()},
            fit_seconds=self.fit_seconds,
        )
        return self.stats

    def _count_sentence(self, padded: list[str]) -> None:
        start = self.order - 1
        for i in range(start, len(padded)):
            gram = (padded[i],)
            self.counts[1][gram] += 1
        for n in range(2, self.order + 1):
            for i in range(0, len(padded) - n + 1):
                end = i + n - 1
                if end < start:
                    continue
                gram = tuple(padded[i : i + n])
                context = gram[:-1]
                word = gram[-1]
                if self.build_index and self.counts[n][gram] == 0:
                    self.index[n].setdefault(context, []).append(word)
                if self.counts[n][gram] == 0:
                    self.context_types[n][context] += 1
                self.counts[n][gram] += 1
                self.context_totals[n][context] += 1

    def _build_kn_counts(self) -> None:
        for n in range(1, self.order):
            for gram, count in self.counts[n + 1].items():
                if count <= 0:
                    continue
                lower = gram[1:]
                context = lower[:-1]
                word = lower[-1]
                if self.kn_counts[n][lower] == 0:
                    self.kn_context_types[n][context] += 1
                self.kn_counts[n][lower] += 1
                self.kn_context_totals[n][context] += 1

    def _prepare_probabilities(self) -> None:
        for n in range(1, self.order + 1):
            self.raw_discounts[n] = estimate_discount(self.counts[n])
        for n in range(1, self.order):
            self.kn_discounts[n] = estimate_discount(self.kn_counts[n])

        self._jm_unigram_total = sum(self.counts[1].values())
        self._jm_unigram_denom = self._jm_unigram_total + self.alpha * max(1, len(self.vocab) - 1)
        self._kn_unigram_total = sum(self.kn_counts[1].values())
        self._kn_unigram_denom = self._kn_unigram_total + self.alpha * max(1, len(self.vocab) - 1)

    def set_smoothing(self, smoothing: str) -> None:
        assert smoothing in {"jm", "kn"}
        self.smoothing = smoothing

    # ---------- 概率 ----------

    def unigram_prob(self, word: str) -> float:
        if self.smoothing == "jm":
            c = self.counts[1].get((word,), 0)
            return (c + self.alpha) / self._jm_unigram_denom
        c = self.kn_counts[1].get((word,), 0)
        return (c + self.alpha) / self._kn_unigram_denom

    def prob(self, context: tuple[str, ...], word: str) -> float:
        if word not in self.vocab_set:
            word = "<unk>"
        context = tuple(context[-(self.order - 1) :]) if self.order > 1 else ()
        return self._prob(context, word)

    def _prob(self, context: tuple[str, ...], word: str) -> float:
        n = len(context) + 1
        if n == 1:
            return self.unigram_prob(word)
        if self.smoothing == "jm":
            return self._prob_jm(context, word, n)
        return self._prob_kn(context, word, n)

    def _prob_jm(self, context: tuple[str, ...], word: str, n: int) -> float:
        if self.context_totals[n].get(context, 0) == 0:
            return self._prob(context[1:], word)
        c_hw = self.counts[n].get(context + (word,), 0)
        c_h = self.context_totals[n][context]
        p_ml = c_hw / c_h
        return self.jm_lambda * p_ml + (1 - self.jm_lambda) * self._prob(context[1:], word)

    def _prob_kn(self, context: tuple[str, ...], word: str, n: int) -> float:
        if n == self.order:
            counts = self.counts[n]
            totals = self.context_totals[n]
            types = self.context_types[n]
            discount = self.raw_discounts[n]
        else:
            counts = self.kn_counts[n]
            totals = self.kn_context_totals[n]
            types = self.kn_context_types[n]
            discount = self.kn_discounts[n]

        c_h = totals.get(context, 0)
        if c_h == 0:
            return self._prob(context[1:], word)
        c_hw = counts.get(context + (word,), 0)
        p = max(c_hw - discount, 0.0) / c_h
        n1plus = types.get(context, 0)
        lam = discount * n1plus / c_h
        return p + lam * self._prob(context[1:], word)

    # ---------- 评估 ----------

    def perplexity(self, sentences: list[str]) -> float:
        pad = ["<s>"] * (self.order - 1)
        total_log = 0.0
        total_tokens = 0
        for sentence in sentences:
            tokens = [t if t in self.vocab_set else "<unk>" for t in self._tokenize(sentence)]
            padded = pad + tokens + ["</s>"]
            for i in range(self.order - 1, len(padded)):
                context = tuple(padded[i - self.order + 1 : i]) if self.order > 1 else ()
                p = self._prob(context, padded[i])
                total_log += math.log(max(p, 1e-12))
                total_tokens += 1
        return math.exp(-total_log / max(1, total_tokens))

    # ---------- 生成 ----------

    def _segment_prompt(self, prompt: str) -> list[str]:
        if self.level == "char":
            return list(prompt.replace(" ", ""))
        if " " in prompt.strip():
            return prompt.split()
        tokens = []
        i = 0
        while i < len(prompt):
            matched = None
            for length in range(min(self.max_word_len, len(prompt) - i), 0, -1):
                piece = prompt[i : i + length]
                if piece in self.vocab_set:
                    matched = piece
                    break
            if matched is None:
                matched = prompt[i] if prompt[i] in self.vocab_set else "<unk>"
                i += 1
            else:
                i += len(matched)
            tokens.append(matched)
        return tokens

    def _candidates(self, context: tuple[str, ...]) -> list[str]:
        seen: set[str] = set()
        words: list[str] = []

        def add(items):
            for item in items:
                if item not in seen and item != "<s>":
                    seen.add(item)
                    words.append(item)

        for n in range(self.order, 1, -1):
            ctx = tuple(context[-(n - 1) :])
            if len(ctx) == n - 1:
                add(self.index[n].get(ctx, ()))
            if len(words) >= 50:
                break
        top_unigrams = sorted(self.counts[1], key=self.counts[1].get, reverse=True)[:200]
        add([g[0] for g in top_unigrams])
        add(["</s>"])
        return words[:5000]

    def generate(
        self,
        prompt: str,
        max_new: int = 40,
        temperature: float = 1.0,
        top_k: int = 20,
        seed: int = 42,
    ) -> dict:
        rng = random.Random(seed)
        prompt_tokens = self._segment_prompt(prompt)
        context = tuple(prompt_tokens[-(self.order - 1) :]) if self.order > 1 else ()
        generated: list[str] = []
        for _ in range(max_new):
            candidates = self._candidates(context)
            scored = [(w, self.prob(context, w)) for w in candidates]
            scored = [(w, p) for w, p in scored if p > 0]
            if not scored:
                break
            if temperature != 1.0:
                scored = [(w, p ** (1.0 / temperature)) for w, p in scored]
            scored.sort(key=lambda x: x[1], reverse=True)
            if top_k > 0:
                scored = scored[:top_k]
            total = sum(p for _, p in scored)
            r = rng.random() * total
            acc = 0.0
            chosen = scored[-1][0]
            for w, p in scored:
                acc += p
                if acc >= r:
                    chosen = w
                    break
            if chosen == "</s>":
                break
            generated.append(chosen)
            context = (context + (chosen,))[-(self.order - 1) :] if self.order > 1 else ()
        joiner = " " if self.level == "word" else ""
        return {
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "continuation_tokens": generated,
            "text": joiner.join(generated),
            "temperature": temperature,
            "top_k": top_k,
        }
