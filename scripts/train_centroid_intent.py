#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
意图中心匹配：从 data/intent_sample.json 训练意图中心（各意图 embedding 均值、L2 归一化），
并在多个 centroid_threshold 下评估（已知意图 precision/recall/F1，低于阈值判为未知意图）。
增强：混淆矩阵（含“未知意图”列）、错误样本导出。

在项目根目录执行:
  python scripts/train_centroid_intent.py
  python scripts/train_centroid_intent.py --export-errors

启用意图中心：config.yaml 中设置 ml.use_centroid: true、ml.centroid_threshold: <选定值>。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.utf8_fix  # noqa: F401  # Windows 下避免 open() 使用 gbk 导致 UnicodeDecodeError

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

SAMPLE_PATH = ROOT / "data" / "intent_sample.json"
REPORTS_DIR = ROOT / "reports"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TEST_SIZE = 0.2
RANDOM_STATE = 42
UNKNOWN_LABEL = "未知意图"


def load_samples(path: Path):
    """加载 [{"text": "...", "intent": "..."}, ...]"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not data or not isinstance(data, list):
        raise ValueError("intent_sample.json 需为非空列表")
    texts = []
    labels = []
    for item in data:
        if not isinstance(item, dict) or "text" not in item or "intent" not in item:
            continue
        texts.append(str(item["text"]).strip())
        labels.append(str(item["intent"]).strip())
    return texts, labels


def evaluate_centroid_at_threshold(enc, centroids, le, test_texts, test_labels, threshold):
    """
    用意图中心 + 阈值做预测，返回 (y_pred_names, max_sims)。
    低于 threshold 的预测为 UNKNOWN_LABEL。
    """
    X = enc.encode(test_texts)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    X = X / norms
    sims = X @ centroids.T  # (n, n_classes)
    max_sims = np.max(sims, axis=1)
    pred_idx = np.argmax(sims, axis=1)
    pred_names = []
    for i, (idx, s) in enumerate(zip(pred_idx, max_sims)):
        if s < threshold:
            pred_names.append(UNKNOWN_LABEL)
        else:
            pred_names.append(le.classes_[idx])
    return pred_names, max_sims


def _save_confusion_matrix_centroid(test_labels, pred_names, class_names, threshold, out_dir: Path):
    """混淆矩阵：行=真实，列=预测；列包含各已知意图 + 未知意图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_pred_labels = list(class_names) + [UNKNOWN_LABEL]
    label_to_idx = {c: i for i, c in enumerate(all_pred_labels)}
    n = len(all_pred_labels)
    cm = np.zeros((n, n), dtype=int)
    true_idx_map = {c: i for i, c in enumerate(class_names)}
    for true_label, pred_label in zip(test_labels, pred_names):
        if true_label not in true_idx_map:
            continue
        row = true_idx_map[true_label]
        col = label_to_idx.get(pred_label, label_to_idx[UNKNOWN_LABEL])
        cm[row, col] += 1
    # 若 test 中没有“未知意图”，则行只有 len(class_names)；为一致，用 class_names + 未知 作为行
    csv_path = out_dir / "confusion_centroid.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("true\\pred," + ",".join(all_pred_labels) + "\n")
        for i, name in enumerate(class_names):
            f.write(name + "," + ",".join(str(int(cm[i, j])) for j in range(n)) + "\n")
    print(f"  混淆矩阵已保存: {csv_path} (threshold={threshold})")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(max(8, n * 0.7), max(6, len(class_names) * 0.6)))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(all_pred_labels)
        ax.set_yticklabels(class_names)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        for i in range(len(class_names)):
            for j in range(n):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black" if cm[i, j] < cm.max() / 2 else "white")
        ax.set_title(f"Centroid Confusion Matrix (threshold={threshold})")
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_heatmap_centroid.png", dpi=120)
        plt.close()
        print(f"  混淆矩阵热力图已保存: {out_dir / 'confusion_heatmap_centroid.png'}")
    except ImportError:
        pass


def _export_misclassified_centroid(test_texts, test_labels, pred_names, max_sims, out_dir: Path):
    """导出预测错误或判为未知的样本。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for text, true_label, pred_label, sim in zip(test_texts, test_labels, pred_names, max_sims):
        if pred_label != true_label or pred_label == UNKNOWN_LABEL:
            errors.append({
                "text": text,
                "true_intent": true_label,
                "pred_intent": pred_label,
                "similarity": float(sim),
            })
    out_path = out_dir / "misclassified_centroid.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    print(f"  错误/未知样本已导出: {out_path} ({len(errors)} 条)")
    return len(errors)


def main():
    parser = argparse.ArgumentParser(description="意图中心匹配：训练与多阈值评估（含混淆矩阵、错误导出）")
    parser.add_argument("--export-errors", action="store_true", help="导出错误及判为未知的样本到 reports/")
    parser.add_argument("--output-dir", type=str, default=None, help="报告输出目录，默认 reports/")
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else REPORTS_DIR

    print("=" * 70)
    print("意图中心匹配：训练与多阈值评估（embedding: paraphrase-multilingual-MiniLM-L12-v2）")
    if args.export_errors:
        print("  [增强] 导出错误/未知样本到 reports/")
    print("=" * 70)

    if not SAMPLE_PATH.exists():
        print(f"错误: 未找到 {SAMPLE_PATH}")
        return 1

    texts, labels = load_samples(SAMPLE_PATH)
    print(f"\n加载样本: {len(texts)} 条")
    if len(texts) != len(labels) or len(texts) == 0:
        print("错误: 样本为空或 text/intent 数量不一致")
        return 1

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"划分: 训练 {len(train_texts)} 条, 测试 {len(test_texts)} 条")

    from app.services.ml_classifier import get_embedding_classifier

    enc = get_embedding_classifier()
    print("\n训练意图中心（encode + 按意图求均值 + L2 归一化）...")
    res = enc.train_centroid(train_texts, train_labels)
    if "error" in res:
        print(f"错误: {res['error']}")
        return 1
    print(f"  保存路径: {res['path']}, 意图数: {len(res['classes'])}")

    centroids = enc._centroids
    le = enc._label_encoder
    class_names = list(le.classes_)

    # 评估：各 threshold 下整体指标
    print("\n" + "=" * 70)
    print("各 threshold 下整体指标（测试集；低于阈值计为未知意图）")
    print("=" * 70)
    print(f"  {'threshold':>10} {'precision':>12} {'recall':>12} {'f1':>10} {'判为未知数':>10}")
    print("  " + "-" * 56)

    rows = []
    for t in THRESHOLDS:
        pred_names, max_sims = evaluate_centroid_at_threshold(
            enc, centroids, le, test_texts, test_labels, t
        )
        n_unknown = sum(1 for p in pred_names if p == UNKNOWN_LABEL)
        correct = sum(
            1 for true, pred in zip(test_labels, pred_names)
            if pred != UNKNOWN_LABEL and true == pred
        )
        accepted = sum(1 for p in pred_names if p != UNKNOWN_LABEL)
        prec = correct / accepted if accepted > 0 else 0.0
        rec = correct / len(test_labels) if test_labels else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append((t, prec, rec, f1, n_unknown, pred_names, max_sims))
        print(f"  {t:>10.1f} {prec:>12.4f} {rec:>12.4f} {f1:>10.4f} {n_unknown:>10}")

    best_row = max(rows, key=lambda r: r[3])
    best_threshold = best_row[0]
    best_pred_names = best_row[5]
    best_max_sims = best_row[6]
    print(f"\n建议阈值（F1 最高）: {best_threshold} (precision={best_row[1]:.4f}, recall={best_row[2]:.4f}, F1={best_row[3]:.4f})")

    # 混淆矩阵（在建议阈值下）
    print("\n" + "=" * 70)
    print(f"意图中心 混淆矩阵（threshold={best_threshold}）")
    print("=" * 70)
    _save_confusion_matrix_centroid(test_labels, best_pred_names, class_names, best_threshold, out_dir)

    # 分类报告（已知意图；预测为未知的算该真实类的召回未命中）
    target_names = class_names + [UNKNOWN_LABEL]
    y_true_idx = np.array([class_names.index(l) for l in test_labels])
    y_pred_idx = np.array([
        class_names.index(p) if p in class_names else len(class_names)
        for p in best_pred_names
    ])
    print("\n  分类报告（行=真实意图，预测为未知意图计为最后一列）:")
    print(classification_report(y_true_idx, y_pred_idx, target_names=target_names, zero_division=0))

    if args.export_errors:
        print("\n" + "=" * 70)
        print("导出错误/未知样本（便于错误分析）")
        print("=" * 70)
        _export_misclassified_centroid(test_texts, test_labels, best_pred_names, best_max_sims, out_dir)

    print("\n启用意图中心匹配：在 config/config.yaml 中设置 ml.use_centroid: true, ml.centroid_threshold: <选定值>")
    print("\n[OK] 意图中心训练与评估完成")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
