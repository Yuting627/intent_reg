#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 data/intent_sample.json 加载训练样本，用多种机器学习模型训练意图分类器，
并列出各模型在不同 threshold 下的整体指标（precision / recall / F1），便于选型。

增强：k 折交叉验证、混淆矩阵、概率校准、错误样本导出。

在项目根目录执行:
  python scripts/train_and_eval_intent.py
  python scripts/train_and_eval_intent.py --cv 5 --calibrate --export-errors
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
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report

SAMPLE_PATH = ROOT / "data" / "intent_sample.json"
REPORTS_DIR = ROOT / "reports"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TEST_SIZE = 0.2
RANDOM_STATE = 42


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


def get_classifier_constructors():
    """返回 (模型名, 构造器) 列表，构造器为无参可调用，返回 sklearn 分类器（需支持 predict_proba）。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC

    return [
        ("LogisticRegression", lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, C=0.5)),
        ("RandomForest", lambda: RandomForestClassifier(n_estimators=200, max_depth=24, min_samples_leaf=2, random_state=RANDOM_STATE)),
        ("GradientBoosting", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=6, random_state=RANDOM_STATE, learning_rate=0.1)),
        ("SVC(rbf)", lambda: SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE)),
    ]


def metrics_at_threshold(y_true, y_pred, probs, threshold, class_names):
    """
    probs: (n_samples,) 每个样本的预测置信度（预测类别的概率）
    threshold: 仅当 probs >= threshold 时计为"接受预测"
    返回: overall_precision, overall_recall, per_class_precision, per_class_recall
    """
    n = len(y_true)
    mask = probs >= threshold
    n_above = mask.sum()
    correct_above = np.sum((y_true == y_pred) & mask)

    overall_precision = correct_above / n_above if n_above > 0 else 0.0
    overall_recall = correct_above / n if n > 0 else 0.0

    per_class_precision = {}
    per_class_recall = {}
    for c, name in enumerate(class_names):
        true_c = y_true == c
        pred_c = y_pred == c
        n_true_c = np.sum(true_c)
        n_pred_c_above = np.sum(pred_c & mask)
        tp = np.sum(true_c & pred_c & mask)
        per_class_recall[name] = tp / n_true_c if n_true_c > 0 else 0.0
        per_class_precision[name] = tp / n_pred_c_above if n_pred_c_above > 0 else 0.0

    return overall_precision, overall_recall, per_class_precision, per_class_recall


def evaluate_model_at_thresholds(y_true, pred_indices, max_probs, class_names):
    """对单个模型在各 threshold 下计算 (precision, recall, f1)，返回列表。"""
    rows = []
    for t in THRESHOLDS:
        prec, rec, _, _ = metrics_at_threshold(y_true, pred_indices, max_probs, t, class_names)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        n_above = int(np.sum(max_probs >= t))
        rows.append((t, prec, rec, f1, n_above))
    return rows


def _save_confusion_matrix(cm, class_names, model_name, out_dir: Path):
    """保存混淆矩阵为 CSV 和可选热力图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace(" ", "_")
    csv_path = out_dir / f"confusion_{safe_name}.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("true\\pred," + ",".join(str(c) for c in class_names) + "\n")
        for i, name in enumerate(class_names):
            f.write(name + "," + ",".join(str(int(x)) for x in cm[i]) + "\n")
    print(f"  混淆矩阵已保存: {csv_path}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.8), max(6, len(class_names) * 0.6)))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black" if cm[i, j] < cm.max() / 2 else "white")
        ax.set_title(f"Confusion Matrix ({model_name})")
        fig.tight_layout()
        fig.savefig(out_dir / f"confusion_heatmap_{safe_name}.png", dpi=120)
        plt.close()
        print(f"  混淆矩阵热力图已保存: {out_dir / f'confusion_heatmap_{safe_name}.png'}")
    except ImportError:
        pass


def _export_misclassified(test_texts, test_labels, pred_indices, max_probs, class_names, model_name, out_dir: Path):
    """导出预测错误的样本到 JSON，便于错误分析。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for i, (text, true_label) in enumerate(zip(test_texts, test_labels)):
        pred_idx = pred_indices[i]
        pred_label = class_names[pred_idx]
        if pred_label != true_label:
            errors.append({
                "text": text,
                "true_intent": true_label,
                "pred_intent": pred_label,
                "confidence": float(max_probs[i]),
            })
    safe_name = model_name.replace(" ", "_")
    out_path = out_dir / f"misclassified_{safe_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    print(f"  错误样本已导出: {out_path} ({len(errors)} 条)")
    return len(errors)


def main():
    parser = argparse.ArgumentParser(description="意图分类：多模型训练与评估（含交叉验证、混淆矩阵、校准、错误导出）")
    parser.add_argument("--cv", type=int, default=0, help="k 折交叉验证，0 表示不跑 CV；建议 5 或 10")
    parser.add_argument("--cv-repeats", type=int, default=3, help="重复次数（与 --cv 合用）：RepeatedStratifiedKFold，总折数 = cv × cv-repeats，提高估计精度")
    parser.add_argument("--calibrate", action="store_true", help="对最佳模型做概率校准后保存")
    parser.add_argument("--export-errors", action="store_true", help="导出测试集上的错误样本到 reports/")
    parser.add_argument("--output-dir", type=str, default=None, help="报告与错误样本输出目录，默认 reports/")
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else REPORTS_DIR

    print("=" * 70)
    print("意图分类：多模型训练 + 各 threshold 整体指标对比（intent_sample.json）")
    if args.cv > 0:
        print(f"  [增强] {args.cv} 折交叉验证")
    if args.calibrate:
        print("  [增强] 对最佳模型做概率校准")
    if args.export_errors:
        print("  [增强] 导出错误样本到 reports/")
    print("=" * 70)

    if not SAMPLE_PATH.exists():
        print(f"错误: 未找到 {SAMPLE_PATH}")
        return 1

    texts, labels = load_samples(SAMPLE_PATH)
    print(f"\n加载样本: {len(texts)} 条")
    if len(texts) != len(labels) or len(texts) == 0:
        print("错误: 样本为空或 text/intent 数量不一致")
        return 1

    classes = sorted(set(labels))
    print(f"意图类别数: {len(classes)}")
    print(f"类别: {classes}")

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"\n划分: 训练 {len(train_texts)} 条, 测试 {len(test_texts)} 条")

    from app.services.ml_classifier import get_embedding_classifier

    enc = get_embedding_classifier()
    print("\n编码文本（Embedding）...")
    X_train = enc.encode(train_texts)
    X_test = enc.encode(test_texts)
    le = LabelEncoder()
    y_train = le.fit_transform(train_labels)
    y_test = le.transform(test_labels)
    class_names = list(le.classes_)

    # ----- 可选：k 折交叉验证 -----
    if args.cv > 0:
        print("\n" + "=" * 70)
        print(f"{args.cv} 折分层交叉验证（训练集）")
        print("=" * 70)
        skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=RANDOM_STATE)
        constructors = get_classifier_constructors()
        for model_name, ctor in constructors:
            try:
                clf = ctor()
                scoring = ["precision_weighted", "recall_weighted", "f1_weighted"]
                cv_res = cross_validate(clf, X_train, y_train, cv=skf, scoring=scoring)
                p_mean, p_std = cv_res["test_precision_weighted"].mean(), cv_res["test_precision_weighted"].std()
                r_mean, r_std = cv_res["test_recall_weighted"].mean(), cv_res["test_recall_weighted"].std()
                f_mean, f_std = cv_res["test_f1_weighted"].mean(), cv_res["test_f1_weighted"].std()
                print(f"  {model_name}: P={p_mean:.4f}+/-{p_std:.4f}  R={r_mean:.4f}+/-{r_std:.4f}  F1={f_mean:.4f}+/-{f_std:.4f}")
            except Exception as e:
                print(f"  {model_name}: 跳过 ({e})")

    # ----- 训练各模型并在测试集上评估 -----
    constructors = get_classifier_constructors()
    all_results = []

    for model_name, ctor in constructors:
        print(f"\n--- 训练 {model_name} ---")
        try:
            clf = ctor()
            clf.fit(X_train, y_train)
            probs_arr = clf.predict_proba(X_test)
            pred_indices = np.argmax(probs_arr, axis=1)
            max_probs = np.max(probs_arr, axis=1)
            rows = evaluate_model_at_thresholds(y_test, pred_indices, max_probs, class_names)
            all_results.append((model_name, clf, rows, pred_indices, max_probs))
        except Exception as e:
            print(f"  跳过 {model_name}: {e}")
            continue

    # ----- 各模型在不同 threshold 下的整体指标 -----
    print("\n" + "=" * 70)
    print("各模型在不同 threshold 下的整体指标（测试集）")
    print("=" * 70)

    for item in all_results:
        model_name, _clf, rows = item[0], item[1], item[2]
        print(f"\n【{model_name}】")
        print(f"  {'threshold':>10} {'precision':>12} {'recall':>12} {'f1':>10} {'预测数(>=t)':>12}")
        print("  " + "-" * 58)
        for t, prec, rec, f1, n_above in rows:
            print(f"  {t:>10.1f} {prec:>12.4f} {rec:>12.4f} {f1:>10.4f} {n_above:>12}")

    # ----- 汇总表：各模型 × 各 threshold 的 F1 -----
    print("\n" + "=" * 70)
    print("汇总：各模型在各 threshold 下的 F1（便于对比选型）")
    print("=" * 70)
    th_header = "  " + "".join(f"{t:>8.1f}" for t in THRESHOLDS)
    print(f"  {'模型':<22}{th_header}")
    print("  " + "-" * (22 + 8 * len(THRESHOLDS)))
    for item in all_results:
        model_name, rows = item[0], item[2]
        f1s = [f1 for (_, _, _, f1, _) in rows]
        line = "  " + model_name[:20].ljust(22) + "".join(f"{f:>8.4f}" for f in f1s)
        print(line)

    # ----- 选最佳模型（按 threshold=0.5 的 F1）-----
    best_name = None
    best_f1 = -1.0
    best_clf = None
    best_pred = None
    best_probs = None
    best_idx = -1
    for idx, item in enumerate(all_results):
        model_name, clf, rows = item[0], item[1], item[2]
        f1_at_05 = next((f1 for t, _, _, f1, _ in rows if t == 0.5), 0.0)
        if f1_at_05 > best_f1:
            best_f1 = f1_at_05
            best_name = model_name
            best_clf = clf
            best_pred = item[3]
            best_probs = item[4]
            best_idx = idx

    # ----- 混淆矩阵（最佳模型）-----
    if best_name and best_pred is not None:
        cm = confusion_matrix(y_test, best_pred)
        print("\n" + "=" * 70)
        print(f"最佳模型 [{best_name}] 混淆矩阵（threshold=0.5 时按 argmax 预测）")
        print("=" * 70)
        print("  行=真实, 列=预测")
        _save_confusion_matrix(cm, class_names, best_name, out_dir)
        print("\n  分类报告:")
        print(classification_report(y_test, best_pred, target_names=class_names, zero_division=0))

    # ----- 概率校准（可选）-----
    if best_name and best_clf is not None and args.calibrate:
        print("\n" + "=" * 70)
        print("对最佳模型做概率校准（CalibratedClassifierCV）")
        print("=" * 70)
        try:
            from sklearn.calibration import CalibratedClassifierCV
            calibrated = CalibratedClassifierCV(best_clf, cv=3, method="isotonic")
            calibrated.fit(X_train, y_train)
            best_clf = calibrated
            print("  校准完成，将保存校准后的模型")
        except Exception as e:
            print(f"  校准失败: {e}，仍保存未校准模型")

    # ----- 保存最佳模型 -----
    if best_name and best_clf is not None:
        import joblib
        d = ROOT / "models"
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_clf, d / "classifier.pkl")
        joblib.dump(le, d / "labels.pkl")
        np.save(d / "embeddings.npy", X_train)
        suffix = "_calibrated" if args.calibrate else ""
        print(f"\n已按 threshold=0.5 的 F1 保存最佳模型: {best_name}{suffix} -> models/classifier.pkl")

    # ----- 导出错误样本（最佳模型）-----
    if args.export_errors and best_name and best_pred is not None and best_probs is not None:
        print("\n" + "=" * 70)
        print("导出错误样本（便于错误分析）")
        print("=" * 70)
        _export_misclassified(
            test_texts, test_labels, best_pred, best_probs, class_names, best_name, out_dir
        )

    # ----- 最佳模型 per-class 报告 -----
    if all_results and best_name:
        print("\n" + "=" * 70)
        print(f"最佳模型 [{best_name}] 各 threshold 下、各意图类别的精确率与召回率")
        print("=" * 70)
        best_rows = all_results[best_idx][2]
        best_clf = all_results[best_idx][1]
        probs_arr = best_clf.predict_proba(X_test)
        pred_indices = np.argmax(probs_arr, axis=1)
        max_probs = np.max(probs_arr, axis=1)
        for t in THRESHOLDS:
            _, _, per_prec, per_rec = metrics_at_threshold(y_test, pred_indices, max_probs, t, class_names)
            print(f"\n--- threshold = {t} ---")
            print(f"  {'意图':<20} {'精确率':>10} {'召回率':>10}")
            print("  " + "-" * 42)
            for name in class_names:
                print(f"  {name:<20} {per_prec[name]:>10.4f} {per_rec[name]:>10.4f}")

    print("\n[OK] 训练与评估完成")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
