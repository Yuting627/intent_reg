"""配置加载：支持 YAML 与默认值"""
import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class RulesConfig(BaseModel):
    keyword_source: str = "config"  # excel | database | config
    excel_path: str = "data/keywords.xlsx"
    excel_sheet: str = "Sheet1"
    excel_intent_column: str = "intent"
    excel_keyword_column: str = "keyword"
    database_url: str = "sqlite:///data/intent.db"
    database_table: str = "keywords"
    database_intent_column: str = "intent"
    database_keyword_column: str = "keyword"
    match_mode: str = "contains"  # exact | contains | regex
    case_sensitive: bool = False
    # 内联关键词（config 来源时用）
    keywords: list[dict] = Field(default_factory=list)  # [{"intent": "xx", "keyword": "yy"}, ...]


class MLConfig(BaseModel):
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"  # 意图中心与分类器共用此模型
    use_centroid: bool = False  # True 时使用意图中心 + 余弦相似度匹配，否则使用分类器
    centroid_threshold: float = 0.5  # 相似度低于此阈值判为未知意图
    cluster_model_path: str = "models/cluster.pkl"
    classifier_model_path: str = "models/classifier.pkl"
    label_encoder_path: str = "models/labels.pkl"
    centroid_path: str = "models/centroids.npy"
    embedding_cache_path: str = "models/embeddings.npy"
    min_confidence: float = 0.5
    # 微调深度学习模型（Transformers 文本分类）
    use_finetuned: bool = False  # True 时优先使用微调后的预训练模型做意图分类
    finetuned_model_path: str = "models/finetuned_intent"  # 微调后模型目录
    finetuned_base_model: str = "hfl/chinese-bert-wwm-ext"  # 微调前基座（中文推荐）


class LLMConfig(BaseModel):
    api_base: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-3.5-turbo"
    max_tokens: int = 256
    rule_confidence_threshold: float = 0.7
    confirm_threshold: float = 0.6


class ConfirmationConfig(BaseModel):
    enabled: bool = True
    max_retries: int = 2


class QwenEmbeddingConfig(BaseModel):
    """Qwen 文本与多模态 Embedding API（DashScope）"""
    api_key: str = ""
    # 文本 embedding（OpenAI 兼容接口）
    text_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    text_model: str = "text-embedding-v4"
    text_dimensions: Optional[int] = None  # 如 1024
    # 多模态 embedding
    multimodal_base_url: str = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"
    multimodal_model: str = "qwen3-vl-embedding"
    multimodal_dimension: Optional[int] = None  # 如 1024
    multimodal_fps: Optional[float] = None
    multimodal_instruct: Optional[str] = None


class DoubaoIntentConfig(BaseModel):
    """豆包大模型 API，用于意图样本生成（OpenAI 兼容 chat completions）"""
    api_key: str = ""
    api_key_base64: bool = False  # 若 api_key 为 base64 编码则设为 true，请求前会解码
    api_base: str = "https://ark.cn-beijing.volces.com/api/v3"
    model: str = "doubao-seed-2-0-pro-260215"  # 推理接入点 ID 或模型名
    max_tokens: int = 8192
    temperature: float = 0.7
    timeout: int = 600  # 请求超时秒数（生成长文本时建议 300～600）
    stream: bool = True  # 是否流式返回，逐字输出


class Settings(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    ml: MLConfig = Field(default_factory=MLConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    confirmation: ConfirmationConfig = Field(default_factory=ConfirmationConfig)
    qwen_embedding: Optional[QwenEmbeddingConfig] = Field(default_factory=QwenEmbeddingConfig)
    doubao_intent: Optional[DoubaoIntentConfig] = Field(default_factory=DoubaoIntentConfig)

    @property
    def server_host(self) -> str:
        return self.server.host

    @property
    def server_port(self) -> int:
        return self.server.port


def _config_path() -> Path:
    base = Path(__file__).resolve().parent.parent.parent
    return base / "config" / "config.yaml"


def get_settings() -> Settings:
    path = _config_path()
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return Settings(**data)
    return Settings()
