#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按顺序执行各模块的单独调试脚本。
在项目根目录执行: python scripts/run_all_debug.py
可选: python scripts/run_all_debug.py rule ml  只跑 rule 和 ml
"""
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ("config", "debug_config.py"),
    ("rule", "debug_rule_matcher.py"),
    ("ml", "debug_ml_classifier.py"),
    ("llm", "debug_llm_intent.py"),
    ("pipeline", "debug_intent_pipeline.py"),
    ("qwen", "debug_qwen_embedding.py"),
]


def main():
    want = sys.argv[1:] if len(sys.argv) > 1 else [name for name, _ in SCRIPTS]
    for name, script in SCRIPTS:
        if name not in want:
            continue
        path = ROOT / script
        if not path.exists():
            print(f"[SKIP] {script} 不存在\n")
            continue
        print(f"\n>>> 运行 {script}\n")
        ret = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(ROOT.parent),
        )
        if ret.returncode != 0:
            print(f"[FAIL] {script} 退出码 {ret.returncode}\n")
            return ret.returncode
    print("\n全部调试脚本执行完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
