#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
规则匹配模块单独调试。
在项目根目录执行: python scripts/debug_rule_matcher.py
"""
import sys
from pathlib import Path

# 保证可导入 app
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    print("=" * 50)
    print("模块: 规则匹配 (rule_matcher)")
    print("=" * 50)

    from app.core.config import get_settings
    from app.services.rule_matcher import get_all_keyword_pairs, get_rule_matcher

    settings = get_settings()
    source = settings.rules.keyword_source or "config"
    print(f"配置: keyword_source={source}, match_mode={settings.rules.match_mode}, case_sensitive={settings.rules.case_sensitive}")

    pairs = get_all_keyword_pairs()
    print(f"加载关键词数量: {len(pairs)}")
    if not pairs:
        if source == "excel":
            print("  [提示] 请检查 config.yaml 中 rules.excel_path 路径及列名（excel_intent_column / excel_keyword_column）。")
        elif source == "config":
            print("  [提示] 请在 config.yaml 的 rules.keywords 中配置。")
    else:
        for i, (intent, kw) in enumerate(pairs[:8]):
            print(f"  [{i+1}] {intent} -> {kw}")
        if len(pairs) > 8:
            print(f"  ... 共 {len(pairs)} 条")

    matcher = get_rule_matcher()
    # 含大小写、单引号、多余空格/标点的模糊匹配测试
    test_inputs = [
        "欧莱雅在得物的表现怎么样",
        "L'OREAL 在得物的表现",
        "口红的哪个牌子好",
        "乳液  ，哪个牌子好",
        "  欧 莱 雅  ",
        "免水的洗发水卖的最好的是哪个牌子",
        "随便说一句不包含关键词的话",
    ]
    print("\n匹配测试（大小写不敏感，忽略单引号/标点/多余空格）:")
    for text in test_inputs:
        result = matcher.match(text)
        if result:
            print(f"  \"{text}\" -> 意图={result[0]}, 置信度={result[1]:.2f}")
        else:
            print(f"  \"{text}\" -> 未匹配")

    matcher.reload()
    print(f"\n重载后关键词数: {matcher.count()}")
    print("[OK] 规则匹配模块调试完成\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
