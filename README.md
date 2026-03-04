# 意图识别 API

基于 Python 的意图识别服务，支持**规则匹配**、**Embedding + 机器学习分类/聚类**、**LLM 复杂意图识别**与**多轮确认**，并提供前端对话界面调用 API。

## 功能模块

| 模块 | 说明 |
|------|------|
| **规则匹配** | 关键词匹配，关键词来源：Excel / 数据库表 / 配置文件 |
| **Embedding + ML** | 训练 sentence-transformers embedding、训练分类/聚类模型，并用模型做预测 |
| **LLM 识别** | 规则/ML 置信度不足时请求 LLM API 识别复杂意图 |
| **多轮确认** | LLM 置信度低时向用户确认意图 |
| **前端对话** | 对话界面调用 `/api/recognize` 等接口 |

## 项目结构

```
intent_recog/
├── main.py                 # 入口
├── requirements.txt
├── config/
│   └── config.yaml         # 主配置（关键词、LLM、豆包、阈值等）
├── app/
│   ├── api/
│   │   └── routes.py       # API 路由
│   ├── core/
│   │   └── config.py       # 配置加载
│   ├── schemas/
│   │   └── schemas.py      # 请求/响应模型
│   └── services/
│       ├── rule_matcher.py    # 规则匹配（Excel/DB/config）
│       ├── ml_classifier.py   # Embedding + 分类/聚类
│       ├── llm_intent.py      # LLM 意图识别
│       └── intent_pipeline.py # 流水线 + 多轮确认
├── data/                   # Excel、SQLite 等数据目录
├── models/                 # 保存的 ML 模型
└── frontend/
    └── index.html         # 对话界面
```

## 快速开始

### 1. 安装依赖

本项目使用**系统默认 Python 环境**及其库（不要求虚拟环境）。请确保当前终端/IDE 使用的解释器为系统 Python。

```bash
cd intent_recog
pip install -r requirements.txt
```

### 2. 配置

- 编辑 `config/config.yaml`，按需填写 API Key、关键词来源等。
- **规则关键词**：在 `config.yaml` 的 `rules.keywords` 中写 `intent` / `keyword`，或将 `keyword_source` 改为 `excel` / `database` 并配置路径。
- **LLM**：在 `config.yaml` 的 `llm.api_key` 中填写 API Key（不填则仅使用规则 + ML）。

### 3. 启动服务

```bash
python main.py
```

浏览器打开：**http://127.0.0.1:8000** 或 **http://localhost:8000** 使用对话界面（请勿使用 `http://0.0.0.0:8000`，0.0.0.0 仅表示服务监听本机，不能作为访问地址）。API 文档：<http://localhost:8000/docs>。

## API 说明

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/recognize` | POST | 意图识别（规则→ML→LLM，低置信度可触发多轮确认） |
| `/api/confirm` | POST | 用户确认/拒绝意图 |
| `/api/rules/reload` | POST | 重新加载规则（Excel/DB/config） |
| `/api/ml/train/classifier` | POST | 使用 (texts, labels) 训练分类器 |
| `/api/ml/train/cluster` | POST | 使用 texts 训练聚类模型 |
| `/api/ml/status` | GET | 查询 ML 模型是否已加载 |
| `/api/embed/text` | POST | Qwen 文本 Embedding（DashScope 兼容接口） |
| `/api/embed/multimodal` | POST | Qwen 多模态 Embedding（文本/图片/视频） |

### 识别请求示例

```json
POST /api/recognize
{
  "message": "我想查一下余额",
  "session_id": "可选，多轮确认用",
  "skip_confirm": false
}
```

### 响应示例

```json
{
  "intent": "查询余额",
  "confidence": 0.95,
  "source": "rule",
  "need_confirm": false,
  "confirm_message": null,
  "raw_message": "我想查一下余额"
}
```

当 `need_confirm === true` 时，前端可展示 `confirm_message`，用户确认后调用 `/api/confirm`。

## 规则匹配：关键词来源

- **config**：在 `config.yaml` 的 `rules.keywords` 中配置，格式：`[{ "intent": "意图名", "keyword": "关键词" }, ...]`，同一意图可多条。
- **excel**：在 `config.yaml` 中设置 `keyword_source: excel`，并配置 `excel_path`、`excel_sheet`、`excel_intent_column`、`excel_keyword_column`。Excel 中一行为一个意图+关键词。
- **database**：设置 `keyword_source: database`，并配置 `database_url`（如 `sqlite:///data/intent.db`）、表名与列名。表需有意图列和关键词列。

匹配模式 `rules.match_mode`：`exact`（精确）、`contains`（包含）、`regex`（正则）。

## Embedding + 机器学习

- **Embedding 模型**：默认 `paraphrase-multilingual-MiniLM-L12-v2`（支持中文），在 `config.yaml` 的 `ml.embedding_model` 可改。
- **训练分类器**：提供 `texts` 和 `labels`，调用 `POST /api/ml/train/classifier`，模型会保存到 `models/`。
- **训练聚类**：提供 `texts` 和 `n_clusters`，调用 `POST /api/ml/train/cluster`。
- 预测时若已加载模型，会在规则未命中或置信度不足时使用 ML 结果。

## Qwen 文本与多模态 Embedding API

使用阿里云百炼（DashScope）的 Qwen 文本向量与多模态向量接口，需在 `config.yaml` 中配置 `qwen_embedding.api_key`。

- **文本 Embedding**：`POST /api/embed/text`，请求体 `{"texts": ["句子1", "句子2"]}`，返回 `{"embeddings": [[...], [...]]}`。对应 DashScope OpenAI 兼容接口（如 text-embedding-v4）。
- **多模态 Embedding**：`POST /api/embed/multimodal`，请求体 `{"contents": [{"text": "..."}, {"image": "url或base64"}, {"video": "url"}]}`，返回 `{"results": [{"embedding": [...], "type": "text"}, ...]}`。支持文本、图片、视频及融合向量（qwen3-vl-embedding 等）。

配置项见 `config.yaml` 中 `qwen_embedding`：`text_model`、`text_dimensions`、`multimodal_model`、`multimodal_dimension` 等。代码调用见 `app/services/qwen_embedding.py`（`embed_text` / `embed_text_async`、`embed_multimodal` / `embed_multimodal_async`，以及从配置读取的 `get_embedding_from_config` / `get_multimodal_embedding_from_config`）。

## LLM 与多轮确认

- **整合流程**：先由**微调模型**判断意图；若置信度低于 `rule_confidence_threshold`，再调用 **LLM** 判断，最终返回预测结果。每次识别会在控制台与日志中**打印预测过程**（规则 / 微调 / ML / LLM 各步）和**预测结果**（意图、置信度、来源）。
- 在 `config.yaml` 中配置 `llm.api_key`、`llm.api_base`（可选）、`llm.model`。
- `rule_confidence_threshold`：规则/ML 置信度低于该值时才会调用 LLM。
- `confirm_threshold`：LLM 返回置信度低于该值且 `confirmation.enabled` 为 true 时，返回 `need_confirm: true` 和 `confirm_message`，由前端引导用户确认或重新描述。
- 多轮确认会依赖 `session_id` 维护同一会话。

## 前端对话界面

- 访问根路径 `/` 打开对话页，输入文本后调用 `/api/recognize`。
- 当返回 `need_confirm` 时，界面会展示确认提示和「确认」「重新说」按钮，确认时调用 `/api/confirm`。
- 会话 ID 保存在前端（localStorage），便于多轮对话与确认。

## 各模块单独调试

在项目根目录（`intent_recog`）下执行，用于逐模块验证逻辑与配置：

| 脚本 | 说明 | 前置条件 |
|------|------|----------|
| `python scripts/debug_config.py` | 配置加载 | 无 |
| `python scripts/debug_rule_matcher.py` | 规则匹配（关键词加载与匹配） | config 或 Excel/DB 中有关键词 |
| `python scripts/debug_ml_classifier.py` | Embedding + 分类/聚类（encode、训练、预测） | 已安装 sentence-transformers、scikit-learn |
| `python scripts/debug_llm_intent.py` | LLM 意图识别 | 已配置 `llm.api_key` |
| `python scripts/debug_intent_pipeline.py` | 完整流水线（规则→ML→LLM→多轮确认） | 规则/ML 可选，LLM 需 api_key 才走 LLM |
| `python scripts/debug_qwen_embedding.py` | Qwen 文本/多模态 Embedding API | 已配置 `qwen_embedding.api_key` |

一键跑全部调试（按顺序）：

```bash
python scripts/run_all_debug.py
```

只跑指定模块（示例：只跑 config 与 rule）：

```bash
python scripts/run_all_debug.py config rule
```

## 豆包生成意图样本（doubao_intent_sample）

独立模块，通过**豆包大模型 API** 生成意图识别训练样本：在 `config/config.yaml` 中配置 `doubao_intent`（api_key、api_base、model、max_tokens、temperature），执行 `python -m doubao_intent_sample.generate_samples` 即可向豆包发送提示词并获取返回结果，保存到 `data/doubao_intent_samples.json`。

详细配置与使用见 `doubao_intent_sample/README.md`。

## 许可证

MIT



# 豆包生成意图样本
生成一个新模块，doubao_intent_sample
- 用playwright控制chrome浏览器打开豆包，点击登录，登录后，项目中记录cookie
- 再次用浏览器访问豆包，在输入框中输入以下提示词：
```
你是意图识别样本生成专家。用户的范围是想了解得物二级市场的分析员，现在站在用户的角度生成以下意图的训练样本，用户想要关注二级市场现状，概况，和竞品现状
我现在需要为【意图识别】生成训练样本，要求：
1. 每条是真实用户口语，简短自然，像真人说的话
2. 不要格式、不要解释、不要序号
3. 只输出纯文本，一行一条
4. 覆盖不同表达方式：正常、口语、简略、啰嗦、带错别字都可以

已知意图列表：
- 美妆品牌（欧莱雅等）
- 美妆品类（护肤，彩妆，口红等）
- 美妆产品（黑绷带，小棕瓶等）
- 美妆二级市场（美妆二级市场，得物平台美妆品类，其他二手平台美妆品类等）
- 未知意图

请为每个意图生成 50 条训练样本，并导出为json格式
```
- 获取网页对话内容，并存为json格式文件

# LLM 意图识别（Doubao-Seed-2.0-pro）

在 `llm_intent` 模块中，使用 **Doubao-Seed-2.0-pro** 模型识别用户意图。在 `config.yaml` 的 `llm` 中配置豆包 API（`api_base` 指向火山引擎，`model` 为对应接入点），即可使用以下美妆场景提示词：

- **意图类别**：美妆品牌、美妆品类、美妆产品、美妆二级市场、未知意图。
- **要求**：模型仅输出意图类别名称；严格匹配上述类别；支持中英混合/纯英文。

提示词与解析逻辑见 `app/services/llm_intent.py`（`SYSTEM_PROMPT_DOUBAO` 与 `DOUBAO_INTENT_LABELS`）。