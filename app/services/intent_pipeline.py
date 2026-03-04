"""意图识别流水线：规则 -> 微调模型 ->（置信度不足时）-> LLM，以及多轮确认"""
import logging
from typing import Optional

from app.core.config import get_settings
from app.schemas.schemas import IntentResponse
from app.services.rule_matcher import get_rule_matcher
from app.services.ml_classifier import get_embedding_classifier
from app.services.finetuned_classifier import get_finetuned_classifier, is_finetuned_available
from app.services.llm_intent import llm_intent, is_llm_available

logger = logging.getLogger("intent_pipeline")

# 内存会话：session_id -> { "pending_intent", "pending_confidence", "retries" }
_sessions: dict[str, dict] = {}


def _get_session(session_id: Optional[str]) -> Optional[dict]:
    if not session_id:
        return None
    return _sessions.get(session_id)


def _set_session(session_id: str, data: dict) -> None:
    _sessions[session_id] = data


async def recognize_intent(
    message: str,
    session_id: Optional[str] = None,
    skip_confirm: bool = False,
) -> IntentResponse:
    """
    整合流程：规则 -> 微调模型 ->（置信度低于阈值时）-> LLM；并打印预测过程与结果。
    """
    settings = get_settings()
    rule_threshold = settings.llm.rule_confidence_threshold
    confirm_threshold = settings.llm.confirm_threshold
    confirm_enabled = settings.confirmation.enabled
    max_retries = settings.confirmation.max_retries

    steps = []  # 记录预测过程，用于打印

    # 1) 规则匹配
    matcher = get_rule_matcher()
    rule_result = matcher.match(message)
    if rule_result:
        intent, confidence = rule_result
        steps.append(f"[规则] {intent} ({confidence:.2f})")
        if confidence >= rule_threshold:
            _log_prediction(message, steps, intent, confidence, "rule")
            return IntentResponse(
                intent=intent,
                confidence=confidence,
                source="rule",
                need_confirm=False,
                raw_message=message,
            )
        steps.append(f"  置信度 < {rule_threshold}，继续下游")
    else:
        steps.append("[规则] 未命中")

    # 2) 微调模型（优先）；置信度不足则走 LLM
    result_finetuned = None
    if is_finetuned_available():
        result_finetuned = get_finetuned_classifier().predict(message)
        if result_finetuned:
            intent_f, conf_f = result_finetuned
            steps.append(f"[微调模型] {intent_f} ({conf_f:.2f})")
            if conf_f >= rule_threshold:
                _log_prediction(message, steps, intent_f, conf_f, "finetuned")
                return IntentResponse(
                    intent=intent_f,
                    confidence=conf_f,
                    source="finetuned",
                    need_confirm=False,
                    raw_message=message,
                )
            steps.append(f"  置信度 < {rule_threshold}，回退到 LLM")
        else:
            steps.append("[微调模型] 无结果或低于 min_confidence")
    else:
        # 无微调模型时使用 Embedding+分类器/意图中心
        result_ml = get_embedding_classifier().predict(message)
        if result_ml:
            intent_m, conf_m = result_ml
            steps.append(f"[ML] {intent_m} ({conf_m:.2f})")
            if conf_m >= rule_threshold:
                _log_prediction(message, steps, intent_m, conf_m, "ml")
                return IntentResponse(
                    intent=intent_m,
                    confidence=conf_m,
                    source="ml",
                    need_confirm=False,
                    raw_message=message,
                )
            steps.append(f"  置信度 < {rule_threshold}，回退到 LLM")
        else:
            steps.append("[ML] 无结果")

    # 3) LLM
    candidate_intents = None
    if rule_result:
        candidate_intents = [rule_result[0]]
    history = _get_session(session_id)
    history_list = (history.get("history") or []) if history else []
    steps.append("[LLM] 调用中...")
    intent, confidence = await llm_intent(
        message,
        candidate_intents=candidate_intents,
        history=history_list,
    )
    steps.append(f"[LLM] {intent or '未知'} ({confidence:.2f})")

    if intent and confidence >= confirm_threshold:
        _log_prediction(message, steps, intent, confidence, "llm")
        return IntentResponse(
            intent=intent,
            confidence=confidence,
            source="llm",
            need_confirm=False,
            raw_message=message,
        )

    # 4) 多轮确认：置信度低或无法识别
    if (
        confirm_enabled
        and not skip_confirm
        and session_id
        and is_llm_available()
    ):
        session = _get_session(session_id) or {}
        retries = session.get("retries", 0)
        if retries < max_retries:
            _set_session(
                session_id,
                {
                    **session,
                    "pending_intent": intent or "未知",
                    "pending_confidence": confidence,
                    "retries": retries + 1,
                    "last_message": message,
                    "history": (history_list + [
                        {"role": "user", "content": message},
                    ])[-10:],
                },
            )
            confirm_msg = (
                f"您是想表达「{intent}」这个意图吗？请确认或重新描述。"
                if intent
                else "暂时无法准确识别您的意图，请再具体描述一下您的需求。"
            )
            _log_prediction(message, steps, intent or "未知", confidence, "llm", need_confirm=True)
            return IntentResponse(
                intent=intent,
                confidence=confidence,
                source="llm",
                need_confirm=True,
                confirm_message=confirm_msg,
                raw_message=message,
            )

    final_intent = intent or "未知"
    _log_prediction(message, steps, final_intent, confidence, "llm" if intent else "rule")
    return IntentResponse(
        intent=final_intent,
        confidence=confidence,
        source="llm" if intent else "rule",
        need_confirm=False,
        raw_message=message,
    )


def _log_prediction(
    message: str,
    steps: list[str],
    intent: str,
    confidence: float,
    source: str,
    need_confirm: bool = False,
) -> None:
    """打印预测过程与预测结果"""
    sep = "-" * 60
    logger.info(sep)
    logger.info("意图识别 - 预测过程")
    logger.info("用户输入: %s", message[:200] + ("..." if len(message) > 200 else ""))
    for s in steps:
        logger.info("  %s", s)
    logger.info("预测结果: 意图=%s, 置信度=%.2f, 来源=%s%s", intent, confidence, source, " [需确认]" if need_confirm else "")
    logger.info(sep)
    # 同时打印到控制台（便于调试）
    print(sep)
    print("【意图识别 - 预测过程】")
    print(f"  用户输入: {message[:200]}{'...' if len(message) > 200 else ''}")
    for s in steps:
        print(f"  {s}")
    print(f"【预测结果】 意图={intent}  置信度={confidence:.2f}  来源={source}{' [需确认]' if need_confirm else ''}")
    print(sep)


def confirm_intent(session_id: str, intent: str, confirmed: bool) -> dict:
    """用户确认或拒绝意图后更新会话"""
    session = _get_session(session_id)
    if not session:
        return {"success": False, "message": "会话不存在"}
    if confirmed:
        session["confirmed_intent"] = intent
        session["retries"] = 0
    else:
        session["pending_intent"] = None
        session["retries"] = min(session.get("retries", 0), 1)
    _set_session(session_id, session)
    return {"success": True, "intent": intent if confirmed else None}
