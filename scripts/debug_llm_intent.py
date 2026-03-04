#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM 复杂意图识别模块单独调试。
需要 config.yaml 中 llm.api_key 已配置。
在项目根目录执行: python scripts/debug_llm_intent.py
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def main():
    print("=" * 50)
    print("模块: LLM 意图识别 (llm_intent)")
    print("=" * 50)

    from app.core.config import get_settings
    from app.services.llm_intent import llm_intent, is_llm_available

    settings = get_settings()
    has_key = bool(settings.llm.api_key)
    print(f"配置: api_base={settings.llm.api_base}, model={settings.llm.model}")
    print(f"API Key 已配置: {has_key}")

    if not is_llm_available():
        print("\n[跳过] 未配置 llm.api_key，请在 config.yaml 中填写后重试。")
        return 0

    test_input = "我卡里还有多少钱，想查一下"
    print(f"\n测试输入: \"{test_input}\"")
    intent, confidence = await llm_intent(test_input, candidate_intents=["查询余额", "转账", "客服"])
    print(f"识别结果: 意图={intent}, 置信度={confidence:.2f}")

    intent2, conf2 = await llm_intent("今天天气怎么样")
    print(f"\n无候选 \"今天天气怎么样\": 意图={intent2}, 置信度={conf2:.2f}")

    print("\n[OK] LLM 意图模块调试完成\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
