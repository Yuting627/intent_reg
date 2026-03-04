#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Embedding + 机器学习分类/聚类模块单独调试。
在项目根目录执行: python scripts/debug_ml_classifier.py
依赖: sentence-transformers, scikit-learn
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    print("=" * 50)
    print("模块: Embedding + ML 分类器 (ml_classifier)")
    print("=" * 50)

    from app.core.config import get_settings
    from app.services.ml_classifier import get_embedding_classifier, _model_dir

    settings = get_settings()
    print(f"配置: embedding_model={settings.ml.embedding_model}")
    print(f"模型目录: {_model_dir()}")

    clf = get_embedding_classifier()

    print("\n1) 文本 -> 向量 (encode)")
    try:
        texts = ["你好世界", "查询余额"]
        vecs = clf.encode(texts)
        print(f"   输入: {texts}")
        print(f"   输出 shape: {vecs.shape}, dtype={vecs.dtype}")
        if vecs.size > 0:
            print(f"   首条前 5 维: {vecs[0][:5].tolist()}")
        print("   [OK] encode 正常")
    except Exception as e:
        print(f"   [FAIL] encode 失败: {e}")
        print("   请确认已安装: pip install sentence-transformers scikit-learn")
        raise

    loaded = clf.load_models()
    print(f"\n2) 已保存模型加载: {loaded}")
    if loaded:
        print(f"   模式: {'聚类' if clf._use_cluster else '分类器'}")
        pred = clf.predict("我想查余额")
        if pred:
            print(f"   预测 \"我想查余额\" -> 意图={pred[0]}, 置信度={pred[1]:.2f}")
        else:
            print("   预测 \"我想查余额\" -> 无结果")
    else:
        print("   未找到 models/classifier.pkl 或 models/cluster.pkl")

    print("\n3) 快速训练聚类（2 条样本, 2 类）")
    try:
        out = clf.train_cluster(["查余额", "转账"], n_clusters=2)
        if "error" in out:
            print(f"   {out['error']}")
        else:
            print(f"   训练结果: {out}")
            p = clf.predict("我要转账")
            print(f"   预测 \"我要转账\" -> {p}")
    except Exception as e:
        print(f"   异常: {e}")

    print("\n[OK] ML 分类器模块调试完成\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
