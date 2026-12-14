"""项目路径常量。

G 盘下的模型与数据集均为只读资产：代码只允许读取，禁止写入、移动或删除。
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# 只读资产（来自用户已有的 G 盘缓存）
G_MODELS_DIR = Path("G:/Models/HF")
G_DATASETS_DIR = Path("G:/DataSets")

QWEN_0_8B = G_MODELS_DIR / "Qwen" / "Qwen3.5-0.8B"
QWEN_2B = G_MODELS_DIR / "Qwen" / "Qwen3.5-2B"
QWEN_EMBEDDING_0_6B = G_MODELS_DIR / "Qwen" / "Qwen3-Embedding-0.6B"
QWEN_RERANKER_0_6B = G_MODELS_DIR / "Qwen" / "Qwen3-Reranker-0.6B"
BGE_M3 = G_MODELS_DIR / "BAAI" / "bge-m3"
BGE_RERANKER = G_MODELS_DIR / "BAAI" / "bge-reranker-v2-m3"
