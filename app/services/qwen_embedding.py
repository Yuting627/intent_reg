"""
Qwen 文本与多模态 Embedding API 调用。

- 文本：使用 DashScope OpenAI 兼容接口 (compatible-mode/v1/embeddings)
- 多模态：使用 DashScope 多模态向量接口 (multimodal-embedding)

注意：请求使用 HTTP/1.1（http2=False），避免在代理/防火墙环境下出现
SSL UNEXPECTED_EOF_WHILE_READING 等协议中断错误。
"""

from typing import Any, Optional

import httpx


# ---------- 文本 Embedding（OpenAI 兼容） ----------

TEXT_EMBEDDING_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
MULTIMODAL_EMBEDDING_URL = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"


def embed_text(
    texts: list[str],
    api_key: str,
    base_url: Optional[str] = None,
    model: str = "text-embedding-v4",
    dimensions: Optional[int] = None,
    encoding_format: str = "float",
) -> list[list[float]]:
    """
    调用 Qwen 文本 Embedding API（DashScope OpenAI 兼容接口）。

    :param texts: 待向量化的文本列表，单次最多 10 条，单条最长 8192 token（v4）
    :param api_key: DashScope API Key
    :param base_url: 可选，默认阿里云 compatible-mode；可改为自建或代理
    :param model: 模型名，如 text-embedding-v4 / text-embedding-v3
    :param dimensions: 可选，向量维度（v4: 64~2048；v3: 512/768/1024）
    :param encoding_format: float 或 base64
    :return: 与 texts 顺序一致的向量列表，每条为 list[float]
    :raises: 请求失败时抛出异常
    """
    url = (base_url or TEXT_EMBEDDING_URL).rstrip("/")
    if not url.endswith("/embeddings"):
        url = f"{url}/embeddings" if "/embeddings" not in url else url
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "input": texts if len(texts) > 1 else (texts[0] if texts else ""),
    }
    if dimensions is not None:
        payload["dimensions"] = dimensions
    if encoding_format:
        payload["encoding_format"] = encoding_format

    with httpx.Client(timeout=60.0, http2=False) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    if "data" not in data:
        raise ValueError(f"API 返回格式异常: {data}")
    # 按 index 排序后取 embedding
    items = sorted(data["data"], key=lambda x: x.get("index", 0))
    return [item["embedding"] for item in items]


async def embed_text_async(
    texts: list[str],
    api_key: str,
    base_url: Optional[str] = None,
    model: str = "text-embedding-v4",
    dimensions: Optional[int] = None,
    encoding_format: str = "float",
) -> list[list[float]]:
    """embed_text 的异步版本，用于 FastAPI 等异步环境。"""
    url = (base_url or TEXT_EMBEDDING_URL).rstrip("/")
    if not url.endswith("/embeddings"):
        url = f"{url}/embeddings" if "/embeddings" not in url else url
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "input": texts if len(texts) > 1 else (texts[0] if texts else ""),
    }
    if dimensions is not None:
        payload["dimensions"] = dimensions
    if encoding_format:
        payload["encoding_format"] = encoding_format

    async with httpx.AsyncClient(timeout=60.0, http2=False) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    if "data" not in data:
        raise ValueError(f"API 返回格式异常: {data}")
    items = sorted(data["data"], key=lambda x: x.get("index", 0))
    return [item["embedding"] for item in items]


# ---------- 多模态 Embedding（文本 / 图片 / 视频） ----------


def _normalize_content(item: dict[str, Any]) -> dict[str, Any]:
    """确保 content 项格式符合 API：text/image/video/multi_images。"""
    out: dict[str, Any] = {}
    if "text" in item and item["text"]:
        out["text"] = str(item["text"])
    if "image" in item and item["image"]:
        out["image"] = item["image"]  # URL 或 data:image/xxx;base64,...
    if "video" in item and item["video"]:
        out["video"] = item["video"]  # 仅 URL
    if "multi_images" in item and item["multi_images"]:
        out["multi_images"] = list(item["multi_images"])
    return out if out else {"text": ""}


def embed_multimodal(
    contents: list[dict[str, Any]],
    api_key: str,
    base_url: Optional[str] = None,
    model: str = "qwen3-vl-embedding",
    dimension: Optional[int] = None,
    output_type: str = "dense",
    fps: Optional[float] = None,
    instruct: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    调用 Qwen 多模态 Embedding API（DashScope 多模态向量接口）。

    :param contents: 内容列表。每项为 dict，支持：
        - {"text": "一段文本"}
        - {"image": "图片 URL 或 Base64 Data URI"}
        - {"video": "视频 URL"}（仅 URL）
        - {"multi_images": ["url1", "url2"]}（仅部分模型支持）
        - 融合向量：同一项内 {"text": "...", "image": "..."} 等组合
    :param api_key: DashScope API Key
    :param base_url: 可选，默认官方多模态端点
    :param model: 模型名，如 qwen3-vl-embedding / qwen2.5-vl-embedding / tongyi-embedding-vision-plus
    :param dimension: 可选，输出向量维度（依模型不同可选范围不同）
    :param output_type: dense
    :param fps: 可选，视频抽帧比例 [0,1]
    :param instruct: 可选，任务说明（英文更佳）
    :return: 与 contents 顺序一致的结果列表，每项 {"embedding": list[float], "type": "text"|"image"|"video"|"vl"}
    """
    url = base_url or MULTIMODAL_EMBEDDING_URL
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    input_contents = [_normalize_content(c) for c in contents]
    payload: dict[str, Any] = {
        "model": model,
        "input": {"contents": input_contents},
    }
    params: dict[str, Any] = {"output_type": output_type}
    if dimension is not None:
        params["dimension"] = dimension
    if fps is not None:
        params["fps"] = fps
    if instruct:
        params["instruct"] = instruct
    if params:
        payload["parameters"] = params

    with httpx.Client(timeout=120.0, http2=False) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    if "output" not in data or "embeddings" not in data["output"]:
        code = data.get("code", "")
        msg = data.get("message", str(data))
        raise ValueError(f"多模态 API 错误: {code} {msg}")
    items = sorted(data["output"]["embeddings"], key=lambda x: x.get("index", 0))
    return [
        {"embedding": item["embedding"], "type": item.get("type", "text")}
        for item in items
    ]


async def embed_multimodal_async(
    contents: list[dict[str, Any]],
    api_key: str,
    base_url: Optional[str] = None,
    model: str = "qwen3-vl-embedding",
    dimension: Optional[int] = None,
    output_type: str = "dense",
    fps: Optional[float] = None,
    instruct: Optional[str] = None,
) -> list[dict[str, Any]]:
    """embed_multimodal 的异步版本。"""
    url = base_url or MULTIMODAL_EMBEDDING_URL
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    input_contents = [_normalize_content(c) for c in contents]
    payload: dict[str, Any] = {
        "model": model,
        "input": {"contents": input_contents},
    }
    params: dict[str, Any] = {"output_type": output_type}
    if dimension is not None:
        params["dimension"] = dimension
    if fps is not None:
        params["fps"] = fps
    if instruct:
        params["instruct"] = instruct
    if params:
        payload["parameters"] = params

    async with httpx.AsyncClient(timeout=120.0, http2=False) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    if "output" not in data or "embeddings" not in data["output"]:
        code = data.get("code", "")
        msg = data.get("message", str(data))
        raise ValueError(f"多模态 API 错误: {code} {msg}")
    items = sorted(data["output"]["embeddings"], key=lambda x: x.get("index", 0))
    return [
        {"embedding": item["embedding"], "type": item.get("type", "text")}
        for item in items
    ]


# ---------- 便捷封装：从配置读取并调用 ----------


def get_embedding_from_config(
    texts: list[str],
    use_async: bool = False,
) -> list[list[float]]:
    """
    根据 config 中的 qwen_embedding 配置调用文本 Embedding。
    若未配置 api_key，则抛出 ValueError。
    """
    from app.core.config import get_settings
    s = get_settings()
    q = s.qwen_embedding
    if not q or not q.api_key:
        raise ValueError("未配置 qwen_embedding.api_key")
    if use_async:
        import asyncio
        return asyncio.run(
            embed_text_async(
                texts, q.api_key, q.text_base_url or None,
                q.text_model, q.text_dimensions
            )
        )
    return embed_text(
        texts, q.api_key, q.text_base_url or None,
        q.text_model, q.text_dimensions
    )


def get_multimodal_embedding_from_config(
    contents: list[dict[str, Any]],
    use_async: bool = False,
) -> list[dict[str, Any]]:
    """
    根据 config 中的 qwen_embedding 多模态配置调用多模态 Embedding。
    """
    from app.core.config import get_settings
    s = get_settings()
    q = s.qwen_embedding
    if not q or not q.api_key:
        raise ValueError("未配置 qwen_embedding.api_key")
    if use_async:
        import asyncio
        return asyncio.run(
            embed_multimodal_async(
                contents, q.api_key, q.multimodal_base_url or None,
                q.multimodal_model, q.multimodal_dimension,
                fps=q.multimodal_fps, instruct=q.multimodal_instruct
            )
        )
    return embed_multimodal(
        contents, q.api_key, q.multimodal_base_url or None,
        q.multimodal_model, q.multimodal_dimension,
        fps=q.multimodal_fps, instruct=q.multimodal_instruct
    )
