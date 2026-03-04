#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
通过豆包大模型 API 输入提示词并获取返回结果，保存为 JSON。
配置来自 config/config.yaml 的 doubao_intent（api_key、api_base、model、max_tokens、temperature）。
在项目根目录执行: python -m doubao_intent_sample.generate_samples
"""
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.utf8_fix  # noqa: F401  # Windows 下避免 open() 使用 gbk 导致 UnicodeDecodeError

from doubao_intent_sample.constants import OUTPUT_JSON_PATH, INTENT_SAMPLE_JSON_PATH, DEFAULT_PROMPT


def _normalize_item(item: dict) -> dict | None:
    """统一为 intent_sample 格式：{"text": ..., "intent": ...}"""
    text = item.get("text") or item.get("content") or ""
    intent = item.get("intent") or ""
    return {"text": text.strip(), "intent": intent} if text else None


def merge_doubao_into_intent_sample() -> tuple[int, int]:
    """
    将 doubao_intent_samples.json 中的 samples 合并到 intent_sample.json。
    返回 (原有条数, 合并后总条数)。按 text 去重，新样本追加在后。
    """
    if not OUTPUT_JSON_PATH.exists():
        return 0, 0
    with open(OUTPUT_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples") or []
    new_items = []
    for s in samples:
        row = _normalize_item(s)
        if row:
            new_items.append(row)

    existing = []
    if INTENT_SAMPLE_JSON_PATH.exists():
        with open(INTENT_SAMPLE_JSON_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        existing = [r if isinstance(r, dict) else {} for r in (raw if isinstance(raw, list) else [])]
        existing = [_normalize_item(r) for r in existing if isinstance(r, dict)]
        existing = [r for r in existing if r]

    seen = {r["text"] for r in existing}
    added = 0
    for r in new_items:
        if r["text"] not in seen:
            seen.add(r["text"])
            existing.append(r)
            added += 1

    INTENT_SAMPLE_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INTENT_SAMPLE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=4)
    return len(existing) - added, len(existing)


def _parse_samples_from_content(raw: str) -> list:
    """从模型返回文本中解析 JSON 数组（如 ```json ... ``` 或裸数组）。"""
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
    if json_match:
        raw = json_match.group(1).strip()
    bracket = raw.find("[")
    if bracket < 0:
        return []
    end = raw.rfind("]") + 1
    if end <= bracket:
        return []
    try:
        return json.loads(raw[bracket:end])
    except json.JSONDecodeError:
        return []


async def main() -> int:
    from app.core.config import get_settings

    settings = get_settings()
    cfg = getattr(settings, "doubao_intent", None)
    if not cfg or not cfg.api_key:
        print("请在 config/config.yaml 中配置 doubao_intent.api_key")
        return 1
    api_key = (cfg.api_key or "").strip()
    if getattr(cfg, "api_key_base64", False):
        import base64
        try:
            api_key = base64.b64decode(api_key).decode("utf-8")
        except Exception as e:
            print(f"doubao_intent.api_key base64 解码失败: {e}")
            return 1
    api_base = (cfg.api_base or "").rstrip("/")
    model = cfg.model or "doubao-seed-2-0-pro-260215"
    max_tokens = getattr(cfg, "max_tokens", 8192)
    temperature = getattr(cfg, "temperature", 0.7)
    timeout_sec = getattr(cfg, "timeout", None) or 600
    stream = getattr(cfg, "stream", True)

    try:
        from openai import AsyncOpenAI
        import httpx
    except ImportError:
        print("请先安装: pip install openai httpx")
        return 1

    # 长文本/流式易超时：使用配置的超时（对整次请求生效）
    http_client = httpx.AsyncClient(timeout=float(timeout_sec))
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=api_base,
        http_client=http_client,
    )
    print(f"调用豆包 API: model={model}, max_tokens={max_tokens}, temperature={temperature}, timeout={timeout_sec}s, stream={stream}")
    print("发送提示词并等待返回...\n")

    try:
        if stream:
            content_parts = []
            stream_opts = {"model": model, "messages": [{"role": "user", "content": DEFAULT_PROMPT}], "max_tokens": max_tokens, "temperature": temperature, "stream": True}
            stream_resp = await client.chat.completions.create(**stream_opts)
            async for chunk in stream_resp:
                if not chunk.choices or not chunk.choices[0].delta:
                    continue
                delta = chunk.choices[0].delta
                piece = (getattr(delta, "content", None) or "") or (getattr(delta, "text", None) or "")
                if piece:
                    content_parts.append(piece)
                    sys.stdout.write(piece)
                    sys.stdout.flush()
            sys.stdout.write("\n")
            sys.stdout.flush()
            content = "".join(content_parts).strip()
        else:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": DEFAULT_PROMPT}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"API 调用失败: {e}")
        err_str = str(e).lower()
        if "401" in err_str or "authentication" in err_str or "unauthorized" in err_str:
            print("  [提示] 401 鉴权失败：请确认 doubao_intent.api_key 为火山方舟控制台中的「API Key」原文；")
            print("         若 key 为 base64 编码，请在 config 中设置 api_key_base64: true；")
            print("         model 需为控制台创建的推理接入点 ID（如 ep-xxxxx）。")
        import traceback
        traceback.print_exc()
        return 1

    conversation = [
        {"role": "user", "content": DEFAULT_PROMPT},
        {"role": "assistant", "content": content},
    ]
    samples = _parse_samples_from_content(content)

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "conversation": conversation,
        "samples": samples,
        "prompt_used": DEFAULT_PROMPT[:200] + "..." if len(DEFAULT_PROMPT) > 200 else DEFAULT_PROMPT,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"已保存到: {OUTPUT_JSON_PATH}")
    if samples:
        print(f"已解析出 {len(samples)} 条样本")
        prev, total = merge_doubao_into_intent_sample()
        print(f"已合并到 {INTENT_SAMPLE_JSON_PATH}：本次新增 {total - prev} 条，合计 {total} 条")
    else:
        print("未解析到 JSON 数组，完整回复已保存在 conversation.assistant 中")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\n已取消")
        sys.exit(130)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
