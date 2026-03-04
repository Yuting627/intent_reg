#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
意图分类模型微调：从 data/intent_sample.json 加载数据，在预训练基座（如 hfl/chinese-bert-wwm-ext）
上做序列分类微调，保存到 models/finetuned_intent/，供服务端 use_finetuned 时加载。

依赖: pip install torch transformers
在项目根目录执行:
  python scripts/train_finetune_intent.py
  python scripts/train_finetune_intent.py --use-mirror   # 国内网络 SSL 超时时使用 HF 镜像
  python scripts/train_finetune_intent.py --base-model ./models/chinese-bert-wwm-ext  # 使用已下载的本地模型
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.utf8_fix  # noqa: F401  # Windows 下避免 open() 使用 gbk 导致 UnicodeDecodeError

SAMPLE_PATH = ROOT / "data" / "intent_sample.json"
OUTPUT_DIR = ROOT / "models" / "finetuned_intent"
RANDOM_STATE = 42
MAX_LENGTH = 128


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


def main():
    parser = argparse.ArgumentParser(description="意图分类模型微调（Transformers 序列分类）")
    parser.add_argument("--base-model", type=str, default="hfl/chinese-bert-wwm-ext",
                        help="预训练基座：HuggingFace 模型 id 或本地目录路径（已下载的模型）")
    parser.add_argument("--use-mirror", action="store_true",
                        help="使用 HF 镜像 hf-mirror.com（国内网络出现 SSL/连接超时时使用）")
    parser.add_argument("--output-dir", type=str, default=None, help="微调后保存目录，默认 models/finetuned_intent")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=16, help="训练 batch 大小")
    parser.add_argument("--lr", type=float, default=2e-5, help="学习率")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR

    # 环境与缓存（必须在 import transformers 之前设置）
    import os
    if args.use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("已启用 HuggingFace 镜像: HF_ENDPOINT=https://hf-mirror.com")

    cache_dir = ROOT / ".cache" / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = str(cache_dir)
    if "TRANSFORMERS_CACHE" not in os.environ:
        os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)
    if "HF_HUB_CACHE" not in os.environ:
        os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
    if "TORCH_HOME" not in os.environ:
        os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")

    if not SAMPLE_PATH.exists():
        print(f"错误: 未找到 {SAMPLE_PATH}")
        return 1

    texts, labels = load_samples(SAMPLE_PATH)
    if len(texts) != len(labels) or len(texts) == 0:
        print("错误: 样本为空或 text/intent 数量不一致")
        return 1

    classes = sorted(set(labels))
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for i, c in enumerate(classes)}
    n_labels = len(classes)
    print(f"加载样本: {len(texts)} 条, 意图数: {n_labels}")
    print(f"意图: {classes}")

    # 划分训练/验证
    from sklearn.model_selection import train_test_split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=args.val_ratio, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"训练 {len(train_texts)} 条, 验证 {len(val_texts)} 条")

    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=n_labels,
        id2label=id2label,
        label2id=label2id,
    )

    train_encodings = tokenizer(
        train_texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors=None,
    )
    val_encodings = tokenizer(
        val_texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors=None,
    )

    class IntentDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, label_ids):
            self.encodings = encodings
            self.label_ids = label_ids

        def __len__(self):
            return len(self.label_ids)

        def __getitem__(self, i):
            return {
                "input_ids": torch.tensor(self.encodings["input_ids"][i], dtype=torch.long),
                "attention_mask": torch.tensor(self.encodings["attention_mask"][i], dtype=torch.long),
                "labels": torch.tensor(self.label_ids[i], dtype=torch.long),
            }

    train_label_ids = [label2id[l] for l in train_labels]
    val_label_ids = [label2id[l] for l in val_labels]
    train_dataset = IntentDataset(train_encodings, train_label_ids)
    val_dataset = IntentDataset(val_encodings, val_label_ids)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        seed=RANDOM_STATE,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    model.config.id2label = id2label
    model.config.label2id = label2id
    model.config.save_pretrained(str(out_dir))

    with open(out_dir / "label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)

    # ---------- 微调效果与模型评价 ----------
    print("\n" + "=" * 70)
    print("微调效果与模型评价（验证集）")
    print("=" * 70)

    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    pred_out = trainer.predict(val_dataset)
    pred_ids = pred_out.predictions.argmax(axis=1)
    y_true = val_label_ids
    y_pred = pred_ids.tolist()

    acc = accuracy_score(y_true, y_pred)
    print(f"\n【整体】准确率 Accuracy: {acc:.4f}")

    print("\n【分类报告】每类 Precision / Recall / F1:")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    print("【混淆矩阵】行=真实, 列=预测:")
    col_w = max(4, max(len(c) for c in classes))
    header = " " * (col_w + 1) + "".join(f"{c[:col_w]:>{col_w}}" for c in classes)
    print(header)
    print(" " + "-" * len(header))
    for i, name in enumerate(classes):
        row = " ".join(f"{cm[i, j]:>{col_w}}" for j in range(len(classes)))
        print(f"{name[:col_w]:>{col_w}} {row}")

    # 加权平均 F1（与 classification_report 的 weighted avg 一致）
    from sklearn.metrics import f1_score
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"\n【汇总】Weighted F1: {f1_weighted:.4f}")

    # 保存评估报告到 reports/
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "finetuned_eval_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("微调模型评估报告（验证集）\n")
        f.write("=" * 60 + "\n")
        f.write(f"基座: {args.base_model}\n")
        f.write(f"验证样本数: {len(y_true)}\n")
        f.write(f"准确率: {acc:.4f}\n")
        f.write(f"Weighted F1: {f1_weighted:.4f}\n\n")
        f.write(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))
        f.write("\n混淆矩阵:\n")
        f.write(header + "\n")
        for i, name in enumerate(classes):
            row = " ".join(f"{cm[i, j]:>{col_w}}" for j in range(len(classes)))
            f.write(f"{name[:col_w]:>{col_w}} {row}\n")
    print(f"\n评估报告已保存: {report_path}")

    print("\n微调完成，模型已保存:", out_dir)
    print("启用方式: 在 config/config.yaml 的 ml 下设置 use_finetuned: true")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
