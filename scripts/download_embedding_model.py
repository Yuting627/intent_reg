#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 HuggingFace 下载 sentence-transformers 模型并缓存到项目目录，
避免使用用户主目录 .cache 时的权限问题。

用法（在项目根目录执行）:
  python scripts/download_embedding_model.py

默认下载 config 中的 ml.embedding_model（如 paraphrase-multilingual-MiniLM-L12-v2）。
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 必须在 import 任何 huggingface / torch 相关库之前设置缓存目录
CACHE_DIR = ROOT / ".cache" / "huggingface"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "hub")
# 部分依赖会使用 TORCH_HOME
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")
(ROOT / ".cache" / "torch").mkdir(parents=True, exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    from app.core.config import get_settings
    settings = get_settings()
    model_name = settings.ml.embedding_model
    print(f"缓存目录: {CACHE_DIR}")
    print(f"下载模型: {model_name}")
    print("请稍候...")
    from sentence_transformers import SentenceTransformer
    SentenceTransformer(model_name)
    print("下载完成，模型已缓存。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
