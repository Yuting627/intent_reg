#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Qwen 文本与多模态 Embedding API 模块单独调试。
需要 config.yaml 中 qwen_embedding.api_key 已配置。
在项目根目录执行: python scripts/debug_qwen_embedding.py
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_text():
    print("-" * 40)
    print("1) 文本 Embedding (embed_text)")
    from app.core.config import get_settings
    from app.services.qwen_embedding import embed_text

    s = get_settings()
    if not s.qwen_embedding or not s.qwen_embedding.api_key:
        print("   [跳过] 未配置 qwen_embedding.api_key")
        return
    q = s.qwen_embedding
    try:
        texts = ["多模态向量模型", "文本检索"]
        vecs = embed_text(
            texts, q.api_key, q.text_base_url or None,
            q.text_model, q.text_dimensions,
        )
        print(f"   输入: {texts}")
        print(f"   得到 {len(vecs)} 条向量, 维度={len(vecs[0]) if vecs else 0}")
        if vecs:
            print(f"   首条前 5 维: {[round(x, 4) for x in vecs[0][:5]]}")
        print("   [OK] 文本 Embedding 正常")
    except Exception as e:
        print(f"   [FAIL] {e}")


async def run_text_async():
    print("-" * 40)
    print("2) 文本 Embedding 异步 (embed_text_async)")
    from app.core.config import get_settings
    from app.services.qwen_embedding import embed_text_async

    s = get_settings()
    if not s.qwen_embedding or not s.qwen_embedding.api_key:
        print("   [跳过] 未配置 qwen_embedding.api_key")
        return
    q = s.qwen_embedding
    try:
        vecs = await embed_text_async(
            ["异步测试"], q.api_key, q.text_base_url or None,
            q.text_model, q.text_dimensions,
        )
        print(f"   得到 {len(vecs)} 条向量, 维度={len(vecs[0]) if vecs else 0}")
        print("   [OK] embed_text_async 正常")
    except Exception as e:
        print(f"   [FAIL] {e}")


def run_multimodal():
    print("-" * 40)
    print("3) 多模态 Embedding (embed_multimodal) 仅文本")
    from app.core.config import get_settings
    from app.services.qwen_embedding import embed_multimodal

    s = get_settings()
    if not s.qwen_embedding or not s.qwen_embedding.api_key:
        print("   [跳过] 未配置 qwen_embedding.api_key")
        return
    q = s.qwen_embedding
    try:
        contents = [{"text": "这是一段测试文本，用于多模态向量"}]
        results = embed_multimodal(
            contents, q.api_key, q.multimodal_base_url or None,
            q.multimodal_model, q.multimodal_dimension,
        )
        print(f"   输入: 1 条文本")
        print(f"   得到 {len(results)} 条结果, type={results[0].get('type')}, 维度={len(results[0]['embedding']) if results else 0}")
        print("   [OK] 多模态(纯文本) 正常")
    except Exception as e:
        print(f"   [FAIL] {e}")


def main():
    print("=" * 50)
    print("模块: Qwen 文本 / 多模态 Embedding (qwen_embedding)")
    print("=" * 50)

    from app.core.config import get_settings
    s = get_settings()
    q = getattr(s, "qwen_embedding", None)
    if q:
        print(f"配置: text_model={q.text_model}, multimodal_model={q.multimodal_model}")
    else:
        print("配置: 未找到 qwen_embedding 段")

    run_text()
    asyncio.run(run_text_async())
    run_multimodal()

    print("\n[OK] Qwen Embedding 模块调试完成\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
