"""LLM 复杂意图识别：请求 LLM API（支持 Doubao-Seed-2.0-pro 美妆意图提示词）"""
from typing import Optional

from app.core.config import get_settings

# 美妆场景：Doubao 意图类别（与 README / 豆包样本一致）
DOUBAO_INTENT_LABELS = [
    "美妆品牌",
    "美妆品类",
    "美妆产品",
    "美妆二级市场",
    "未知意图",
]

SYSTEM_PROMPT_DOUBAO = """你的任务是识别用户文本的意图，仅从以下指定意图类别中选择：
意图类别列表：
1. 美妆品牌：询问具体美妆品牌在得物二级市场的表现、行情、数据等（如欧莱雅、兰蔻、MAC、YSL等）；
2. 美妆品类：询问美妆品类（如护肤、彩妆、口红、粉底液等）的整体行情；
3. 美妆产品：询问具体美妆产品（如小棕瓶、黑绷带、小金条口红等）的价格、销量；
4. 美妆二级市场：询问得物美妆二级市场的整体情况、平台对比、溢价、供需等；
5. 未知意图：不属于以上四类的内容（如球鞋、潮牌、无关闲聊等）。

要求：
1. 仅输出意图类别名称，不要输出任何解释、补充说明；
2. 严格匹配上述类别，禁止自创类别；
3. 中英混合/纯英文文本也需按规则识别。"""


async def llm_intent(
    user_input: str,
    candidate_intents: Optional[list[str]] = None,
    history: Optional[list[dict]] = None,
) -> tuple[Optional[str], float]:
    """
    调用 LLM 识别用户意图。
    返回 (intent, confidence)。若 API 不可用或解析失败返回 (None, 0.0)。
    """
    settings = get_settings()
    if not settings.llm.api_key:
        return (None, 0.0)

    try:
        from openai import AsyncOpenAI
    except ImportError:
        return (None, 0.0)

    client = AsyncOpenAI(
        api_key=settings.llm.api_key,
        base_url=settings.llm.api_base.rstrip("/"),
    )

    # 使用美妆意图提示词（Doubao-Seed-2.0-pro 场景）
    system = SYSTEM_PROMPT_DOUBAO
    if candidate_intents:
        system += f"\n\n可选意图列表（从中选择最合适的一个）：{', '.join(candidate_intents)}"

    messages = [{"role": "system", "content": system}]
    if history:
        for h in history[-6:]:
            role = "user" if h.get("role") == "user" else "assistant"
            messages.append({"role": role, "content": h.get("content", "")[:500]})
    messages.append({"role": "user", "content": f"用户文本：{user_input[:1000]}"})

    try:
        resp = await client.chat.completions.create(
            model=settings.llm.model,
            messages=messages,
            max_tokens=settings.llm.max_tokens,
            temperature=0.1,
        )
        content = (resp.choices[0].message.content or "").strip()
    except Exception:
        return (None, 0.0)

    # 解析：支持 "意图|置信度" 或 仅输出意图名称（美妆提示词）
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        if "|" in line:
            parts = line.split("|", 1)
            intent = parts[0].strip()
            try:
                conf = float(parts[1].strip())
            except ValueError:
                conf = 0.5
            if intent and intent != "未知" and intent != "未知意图":
                return (intent, max(0.0, min(1.0, conf)))
            return (None, conf)
        # 仅意图名称：必须在允许列表中
        for label in DOUBAO_INTENT_LABELS:
            if label in line or line == label:
                if label == "未知意图":
                    return (None, 0.0)
                return (label, 0.85)
        if line in ("未知", "未知意图"):
            return (None, 0.0)
    return (None, 0.0)


def is_llm_available() -> bool:
    return bool(get_settings().llm.api_key)
