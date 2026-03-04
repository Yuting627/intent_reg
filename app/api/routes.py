"""意图识别 API 路由"""
import logging
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.schemas.schemas import (
    IntentRequest,
    IntentResponse,
    ConfirmRequest,
    TrainClassifierRequest,
    TrainClusterRequest,
    RuleReloadResponse,
    EmbedTextRequest,
    EmbedTextResponse,
    EmbedMultimodalRequest,
    EmbedMultimodalResponse,
)
from app.services.intent_pipeline import recognize_intent, confirm_intent
from app.services.rule_matcher import get_rule_matcher
from app.services.ml_classifier import get_embedding_classifier
from app.services.qwen_embedding import embed_text_async, embed_multimodal_async

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/recognize")
async def api_recognize(req: IntentRequest):
    """
    意图识别 pipeline：规则 -> 微调/ML -> LLM，返回 JSON。
    成功时返回 intent/confidence/source 等；失败时返回 200 + success=false + error 信息。
    """
    session_id = req.session_id or str(uuid4())
    try:
        result = await recognize_intent(
            message=req.message,
            session_id=session_id,
            skip_confirm=req.skip_confirm,
        )
        result.raw_message = req.message
        return {
            "success": True,
            "session_id": session_id,
            "intent": result.intent,
            "confidence": result.confidence,
            "source": result.source,
            "need_confirm": result.need_confirm,
            "confirm_message": result.confirm_message,
            "raw_message": result.raw_message,
        }
    except Exception as e:
        logger.exception("recognize_intent failed: %s", e)
        return {
            "success": False,
            "session_id": session_id,
            "error": str(e),
            "intent": None,
            "confidence": 0.0,
            "source": "error",
            "need_confirm": False,
            "confirm_message": None,
            "raw_message": req.message,
        }


@router.post("/confirm")
def api_confirm(req: ConfirmRequest):
    """用户确认或修正意图"""
    return confirm_intent(req.session_id, req.intent, req.confirmed)


@router.post("/rules/reload", response_model=RuleReloadResponse)
def api_rules_reload():
    """重新加载规则（Excel/数据库/配置）"""
    matcher = get_rule_matcher()
    matcher.reload()
    return RuleReloadResponse(success=True, count=matcher.count())


@router.post("/ml/train/classifier")
def api_train_classifier(req: TrainClassifierRequest):
    """使用标注数据训练分类器"""
    if len(req.texts) != len(req.labels):
        raise HTTPException(400, "texts 与 labels 数量必须一致")
    clf = get_embedding_classifier()
    out = clf.train_classifier(req.texts, req.labels)
    if "error" in out:
        raise HTTPException(400, out["error"])
    return out


@router.post("/ml/train/cluster")
def api_train_cluster(req: TrainClusterRequest):
    """使用文本训练聚类模型"""
    clf = get_embedding_classifier()
    out = clf.train_cluster(req.texts, req.n_clusters)
    if "error" in out:
        raise HTTPException(400, out["error"])
    return out


@router.get("/ml/status")
def api_ml_status():
    """ML 模型是否已加载"""
    clf = get_embedding_classifier()
    loaded = clf._loaded or clf.load_models()
    return {"loaded": loaded, "mode": "cluster" if clf._use_cluster else "classifier"}


@router.post("/embed/text", response_model=EmbedTextResponse)
async def api_embed_text(req: EmbedTextRequest):
    from app.core.config import get_settings
    s = get_settings()
    if not s.qwen_embedding or not s.qwen_embedding.api_key:
        raise HTTPException(400, "未配置 qwen_embedding.api_key")
    q = s.qwen_embedding
    try:
        embeddings = await embed_text_async(
            req.texts, q.api_key, q.text_base_url or None,
            q.text_model, q.text_dimensions,
        )
    except Exception as e:
        raise HTTPException(502, "文本 Embedding 调用失败: " + str(e))
    return EmbedTextResponse(embeddings=embeddings)


@router.post("/embed/multimodal", response_model=EmbedMultimodalResponse)
async def api_embed_multimodal(req: EmbedMultimodalRequest):
    from app.core.config import get_settings
    s = get_settings()
    if not s.qwen_embedding or not s.qwen_embedding.api_key:
        raise HTTPException(400, "未配置 qwen_embedding.api_key")
    q = s.qwen_embedding
    try:
        results = await embed_multimodal_async(
            req.contents, q.api_key, q.multimodal_base_url or None,
            q.multimodal_model, q.multimodal_dimension,
            fps=q.multimodal_fps, instruct=q.multimodal_instruct,
        )
    except Exception as e:
        raise HTTPException(502, "多模态 Embedding 调用失败: " + str(e))
    return EmbedMultimodalResponse(results=results)
