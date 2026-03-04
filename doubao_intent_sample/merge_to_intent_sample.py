#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将 data/doubao_intent_samples.json 中的 samples 合并到 data/intent_sample.json。
可单独执行，无需调用豆包 API。
在项目根目录执行: python -m doubao_intent_sample.merge_to_intent_sample
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.utf8_fix  # noqa: F401  # Windows 下避免 open() 使用 gbk 导致 UnicodeDecodeError

from doubao_intent_sample.generate_samples import merge_doubao_into_intent_sample
from doubao_intent_sample.constants import OUTPUT_JSON_PATH, INTENT_SAMPLE_JSON_PATH


def main() -> int:
    if not OUTPUT_JSON_PATH.exists():
        print(f"未找到 {OUTPUT_JSON_PATH}，请先运行 generate_samples 生成豆包样本。")
        return 1
    prev, total = merge_doubao_into_intent_sample()
    print(f"已合并到 {INTENT_SAMPLE_JSON_PATH}：本次新增 {total - prev} 条，合计 {total} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
