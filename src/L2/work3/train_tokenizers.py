"""L2 作业3 第 6 章练习：训练 BPE / WordPiece，并与本地 BERT 分词器比较。

指标：tokens/char、chars/token、UNK 率、编码速度。训练用 1 月语料，测试用 2 月语料。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import BertTokenizer

os.environ.setdefault("HF_HUB_OFFLINE", "1")

SPECIALS = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
TRAIN_CHARS = 2_000_000
TEST_CHARS = 200_000


def read_texts(path: str, max_chars: int) -> list[str]:
    texts, total = [], 0
    for line in open(path, encoding="utf-8"):
        obj = json.loads(line)
        texts.append(obj["text"])
        total += len(obj["text"])
        if total >= max_chars:
            break
    return texts


def train_bpe(texts: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def train_wordpiece(texts: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        min_frequency=2,
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def evaluate(name: str, encode, texts: list[str], unk_id: int | None = None) -> dict:
    total_chars = sum(len(t) for t in texts)
    total_tokens = 0
    unk = 0
    started = time.perf_counter()
    for text in texts:
        ids = encode(text)
        total_tokens += len(ids)
        if unk_id is not None:
            unk += sum(1 for i in ids if i == unk_id)
    seconds = time.perf_counter() - started
    return {
        "name": name,
        "chars": total_chars,
        "tokens": total_tokens,
        "tokens_per_char": total_tokens / total_chars,
        "chars_per_token": total_chars / total_tokens,
        "unk_rate": unk / max(1, total_tokens),
        "chars_per_second": total_chars / max(seconds, 1e-9),
        "seconds": seconds,
    }


def main() -> None:
    train_texts = read_texts("data/rmrb1998_clean/char/1998-01.jsonl", TRAIN_CHARS)
    test_texts = read_texts("data/rmrb1998_clean/char/1998-02.jsonl", TEST_CHARS)
    print(f"train sentences={len(train_texts)} chars={sum(map(len, train_texts))}")
    print(f"test sentences={len(test_texts)} chars={sum(map(len, test_texts))}")

    out_dir = Path("models/tokenizers")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for vocab in (8000, 16000, 32000):
        tok = train_bpe(train_texts, vocab)
        tok.save(str(out_dir / f"bpe-{vocab}.json"))
        result = evaluate(f"bpe-{vocab}", lambda t, tok=tok: tok.encode(t, add_special_tokens=False).ids, test_texts, tok.token_to_id("[UNK]"))
        results.append(result)
        print(result)

    wp = train_wordpiece(train_texts, 21128)
    wp.save(str(out_dir / "wordpiece-21128.json"))
    result = evaluate("wordpiece-21128", lambda t: wp.encode(t, add_special_tokens=False).ids, test_texts, wp.token_to_id("[UNK]"))
    results.append(result)
    print(result)

    bert = BertTokenizer.from_pretrained("models/bert-base-chinese")
    result = evaluate(
        "bert-base-chinese",
        lambda t: bert.encode(t, add_special_tokens=False),
        test_texts,
        bert.unk_token_id,
    )
    results.append(result)
    print(result)

    Path("src/L2/work3/tokenizer_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote src/L2/work3/tokenizer_results.json")


if __name__ == "__main__":
    main()
