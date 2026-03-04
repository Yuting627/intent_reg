# 豆包意图样本生成（doubao_intent_sample）

通过**豆包大模型 API**（OpenAI 兼容的 chat completions）输入提示词并获取返回结果，保存为 JSON。模型参数与 API Key 均在配置中设置。

## 配置

在 `config/config.yaml` 中增加或修改 `doubao_intent` 段：

```yaml
doubao_intent:
  api_key: "WkdZM05qWmlZemhoWlRsak5HTXdZemd3TkdWbE5XWXhOV1l4TkdVeFlUZw=="          # 火山方舟 API Key 或兼容接口的 Key
  api_base: "https://ark.cn-beijing.volces.com/api/v3"
  model: "doubao-seed-2-0-pro-260215"   # 推理接入点 ID 或模型名
  max_tokens: 8192
  temperature: 0.7
```

- **api_key**：必填，豆包/火山方舟 API Key。
- **api_base**：可选，默认火山方舟 v3；若使用其他 OpenAI 兼容代理可改为对应 base URL。
- **model**：模型名或火山方舟推理接入点 ID（如 `doubao-seed-2-0-pro-260215` 或 `ep-xxx`）。
- **max_tokens** / **temperature**：可选，按需调整。

## 使用

在项目根目录执行：

```bash
python -m doubao_intent_sample.generate_samples
```

脚本会从配置读取 `doubao_intent`，向豆包 API 发送默认提示词，将返回内容写入 `data/doubao_intent_samples.json`。若返回中包含 JSON 数组，会解析到 `samples` 字段。

## 输出格式

`data/doubao_intent_samples.json` 示例：

```json
{
  "conversation": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ],
  "samples": [],
  "prompt_used": "...",
  "model": "doubao-seed-2-0-pro-260215",
  "max_tokens": 8192,
  "temperature": 0.7
}
```

## 提示词与路径

默认提示词在 `doubao_intent_sample/constants.py` 的 `DEFAULT_PROMPT`；输出路径为 `constants.OUTPUT_JSON_PATH`（默认 `data/doubao_intent_samples.json`），可按需修改。
