"""请求/响应模型"""
from typing import Any, Optional

from pydantic import BaseModel, Field


class IntentRequest(BaseModel):
    """识别意图请求"""
    message: str = Field(..., description="用户输入文本")
    session_id: Optional[str] = Field(None, description="会话 ID，用于多轮确认")
    skip_confirm: bool = Field(False, description="是否跳过多轮确认")


class IntentResponse(BaseModel):
    """意图识别响应"""
    intent: Optional[str] = Field(None, description="识别到的意图")
    confidence: float = Field(0.0, description="置信度 0~1")
    source: str = Field("rule", description="来源: rule | ml | llm")
    need_confirm: bool = Field(False, description="是否需要用户确认")
    confirm_message: Optional[str] = Field(None, description="向用户确认的提示语")
    raw_message: Optional[str] = Field(None, description="原始用户消息")


class ConfirmRequest(BaseModel):
    """用户确认意图请求"""
    session_id: str = Field(..., description="会话 ID")
    intent: str = Field(..., description="用户确认的意图")
    confirmed: bool = Field(True, description="是否确认")


class TrainClassifierRequest(BaseModel):
    """训练分类器请求"""
    texts: list[str] = Field(..., description="训练文本")
    labels: list[str] = Field(..., description="对应意图标签")


class TrainClusterRequest(BaseModel):
    """训练聚类请求"""
    texts: list[str] = Field(..., description="训练文本")
    n_clusters: int = Field(5, ge=1, le=100, description="聚类数")


class RuleReloadResponse(BaseModel):
    """规则重载响应"""
    success: bool = True
    count: int = 0


class EmbedTextRequest(BaseModel):
    """Qwen 文本 Embedding 请求"""
    texts: list[str] = Field(..., description="待向量化的文本列表")


class EmbedTextResponse(BaseModel):
    """文本 Embedding 响应"""
    embeddings: list[list[float]] = Field(..., description="与 texts 顺序一致的向量列表")


class EmbedMultimodalRequest(BaseModel):
    """Qwen 多模态 Embedding 请求"""
    contents: list[dict[str, Any]] = Field(
        ...,
        description='内容列表，如 [{"text": "..."}, {"image": "url或base64"}]'
    )


class EmbedMultimodalResponse(BaseModel):
    """多模态 Embedding 响应"""
    results: list[dict[str, Any]] = Field(
        ...,
        description='每项含 embedding 与 type'
    )
