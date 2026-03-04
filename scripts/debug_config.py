#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
配置加载模块单独调试。
在项目根目录执行: python scripts/debug_config.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    print("=" * 50)
    print("模块: 配置加载 (config)")
    print("=" * 50)

    from app.core.config import get_settings, _config_path

    print(f"配置文件路径: {_config_path()}")
    print(f"存在: {_config_path().exists()}")

    s = get_settings()
    print("\n当前配置摘要:")
    print(f"  server: host={s.server.host}, port={s.server.port}")
    print(f"  rules: keyword_source={s.rules.keyword_source}, match_mode={s.rules.match_mode}")
    print(f"  rules.keywords 条数: {len(s.rules.keywords)}")
    print(f"  ml: embedding_model={s.ml.embedding_model}, min_confidence={s.ml.min_confidence}")
    print(f"  llm: api_base={s.llm.api_base}, model={s.llm.model}, api_key 已配置={bool(s.llm.api_key)}")
    print(f"  confirmation: enabled={s.confirmation.enabled}, max_retries={s.confirmation.max_retries}")
    if s.qwen_embedding:
        print(f"  qwen_embedding: text_model={s.qwen_embedding.text_model}, api_key 已配置={bool(s.qwen_embedding.api_key)}")
    else:
        print("  qwen_embedding: (未配置)")

    print("\n[OK] 配置模块调试完成\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
