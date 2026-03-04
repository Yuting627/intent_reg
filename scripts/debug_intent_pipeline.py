#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
意图识别流水线（规则 -> ML -> LLM -> 多轮确认）单独调试。
在项目根目录执行: python scripts/debug_intent_pipeline.py
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def main():
    print("=" * 50)
    print("模块: 意图识别流水线 (intent_pipeline)")
    print("=" * 50)

    from app.core.config import get_settings
    from app.services.intent_pipeline import recognize_intent, confirm_intent

    settings = get_settings()
    print(f"规则阈值: {settings.llm.rule_confidence_threshold}")
    print(f"确认阈值: {settings.llm.confirm_threshold}, 多轮确认: {settings.confirmation.enabled}")

    test_cases = [
        "我想查一下余额",
        "帮我转 100 块给老王",
        "asdfghjk 随便打的",
    ]
    session_id = "debug_session_001"

    print("\n识别测试:")
    for text in test_cases:
        result = await recognize_intent(text, session_id=session_id, skip_confirm=False)
        print(f"  输入: \"{text}\"")
        print(f"  -> 意图={result.intent}, 置信度={result.confidence:.2f}, 来源={result.source}")
        if result.need_confirm:
            print(f"  -> need_confirm=True, 确认语: {result.confirm_message[:50]}...")
        print()

    r = confirm_intent(session_id, "查询余额", confirmed=True)
    print("确认接口: confirm_intent(session_id, '查询余额', True) ->", r)

    print("\n[OK] 意图流水线模块调试完成\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
