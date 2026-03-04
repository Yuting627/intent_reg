# 意图识别模型优化指南

当前流程：**规则匹配 → ML（Embedding + 分类/意图中心）→ LLM**。可从数据、特征、模型、流水线与评估五方面提升。

---

## 1. 数据层面

| 方向 | 做法 | 说明 |
|-----|------|------|
| **增样本** | 继续用 `doubao_intent_sample` 生成、合并进 `intent_sample.json` | 尤其对少样本意图多生成几条 |
| **类别平衡** | 统计每类数量，对样本少的意图做过采样或生成更多 | 避免模型偏向多样本类 |
| **数据清洗** | 去重、去乱码、统一标点/繁简、修正错误标注 | 减少噪声对 embedding 与分类的干扰 |
| **增强** | 同义改写、近义替换（不改变意图）、回译 | 在不造假的前提下扩充训练集 |
| **划分** | 严格按意图分层划分 train/val/test，避免数据泄露 | 评估更可靠 |

---

## 2. Embedding 与特征

| 方向 | 做法 | 说明 |
|-----|------|------|
| **模型** | 仍用 `paraphrase-multilingual-MiniLM-L12-v2`；若场景以中文为主可尝试 `shibing624/text2vec-base-chinese` | 在 `config.yaml` 的 `ml.embedding_model` 中切换并重训 |
| **归一化** | 意图中心已做 L2 归一化；分类器训练前可对 X 再做 L2 或标准化 | 与当前 centroid 一致，有利于相似度稳定 |
| **维度** | 若用 Qwen 等 API 的 embedding，可固定 `text_dimensions` 与训练时一致 | 避免维度不一致导致重训 |

---

## 3. 模型与超参

### 3.1 分类器（非意图中心时）

- **多模型对比**：已支持 LogisticRegression / RandomForest / GradientBoosting / SVC，用 `scripts/train_and_eval_intent.py` 看各 threshold 下 F1，选最优再保存。
- **调参**：对选中的模型做网格搜索（如 `C`、`max_depth`、`n_estimators`），在验证集上选 F1 最高的配置。
- **校准**：用 `CalibratedClassifierCV` 包装，使输出的“置信度”更接近真实准确率，便于和规则、LLM 的阈值一致。

### 3.2 意图中心匹配

- **阈值**：用 `scripts/train_centroid_intent.py` 在不同 `centroid_threshold` 下看 precision/recall/F1 与“判为未知”数量，在召回与未知识别之间取折中。
- **多阈值**：若需要可扩展为「每意图一个阈值」或「相对最大相似度的 margin」，对难区分类别单独调。

---

## 4. 流水线策略

| 方向 | 做法 | 说明 |
|-----|------|------|
| **规则 + ML 融合** | 规则命中时适当提高置信度或直接采纳；或规则只作候选，ML 再排序 | 在 `intent_pipeline.py` 里调整规则与 ML 的优先级与置信度 |
| **未知意图** | 意图中心模式下低于阈值返回「未知意图」；可对未知抽样走 LLM 或人工标注后加入训练 | 形成闭环 |
| **LLM 候选** | 将规则/ML 的 top-k 意图作为 LLM 的候选，缩小 LLM 输出空间、提高稳定性 | 已在 pipeline 中支持 `candidate_intents` |
| **置信度阈值** | 调 `rule_confidence_threshold`、`confirm_threshold`、`min_confidence`，在“少误判”与“少拒识”之间平衡 | 建议用验证集或线上 A/B 定参 |

---

## 5. 评估与迭代

| 方向 | 做法 | 说明 |
|-----|------|------|
| **分层划分** | `train_test_split(..., stratify=labels)` 已用，可再加一层做 k 折交叉验证 | 更稳的 F1/precision/recall 估计 |
| **每类指标** | 看每个意图的 precision/recall/F1，找出易混淆对（如 A 被识成 B） | 针对性加数据或规则 |
| **混淆矩阵** | 训练脚本中增加 `sklearn.metrics.confusion_matrix` 与热力图 | 可视化易混类 |
| **错误分析** | 导出“预测错误”的样本（真实意图、预测意图、置信度），人工分析规律 | 决定是加规则、加数据还是改模型 |
| **线上监控** | 记录来源（rule/ml/llm）、置信度、是否被确认/纠正 | 用反馈驱动下一轮数据与阈值调整 |

---

## 6. 可落地的下一步（建议顺序）

1. **跑一遍评估**：`python scripts/train_and_eval_intent.py` 和 `python scripts/train_centroid_intent.py`，记录当前 F1 与各阈值表现。
2. **数据**：检查 `intent_sample.json` 中每类样本数，对少样本类补充数据；做一次去重与明显噪声清理。
3. **选模型**：在「分类器」与「意图中心」中二选一（或分场景使用），按 F1 与“未知意图”需求选阈值。
4. **调参**：对选定模型调 1～2 个关键超参，并在同一划分上复跑评估。
5. **校准**：若希望置信度与规则/LLM 对齐，对分类器做概率校准。
6. **错误分析**：导出误判样本，看是否适合用规则或更多数据解决，再迭代。

如需在代码里增加「交叉验证」「混淆矩阵」「校准」或「每意图阈值」，可以指定要改的文件（如 `ml_classifier.py` 或训练脚本），再按需实现。
