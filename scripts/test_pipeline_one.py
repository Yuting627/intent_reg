#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单条测试: 欧莱雅的3CE在得物上的表现怎么样"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def main():
    from app.services.intent_pipeline import recognize_intent

    msg = "欧莱雅的3CE在得物上的表现怎么样"
    print("测试 intent_pipeline")
    print("输入:", msg)
    print()
    result = await recognize_intent(msg, session_id="test_001", skip_confirm=True)
    print()
    print("最终返回: 意图=%s, 置信度=%.2f, 来源=%s" % (result.intent, result.confidence, result.source))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
