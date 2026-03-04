"""规则匹配服务：关键词来自 Excel / 数据库 / 配置文件"""
import re
from pathlib import Path
from typing import Optional

import openpyxl
from app.core.config import get_settings

# 模糊匹配时从文本中移除的字符：单引号（全角/半角及变体）、双引号、常见标点、空白
# 半角单引号: ' ` ´ ；全角单引号: ＇；弯引号/变体: ' ' ‚ ‛ ʻ ʼ ′ ‵
_FUZZY_STRIP_PATTERN = re.compile(
    r"[\s\'\"`´''„‚﹐，。！？；：、\-*.,"
    r"\u0027\u0060\u00b4\u02bb\u02bc\u2018\u2019\u201a\u201b\u2032\u2035\uff07]+"
)


def _normalize_for_fuzzy(text: str, to_lower: bool = True) -> str:
    """规范化文本用于模糊匹配：转小写、去掉单引号（含全角＇与半角'及弯引号等）/标点/空格。"""
    if not text:
        return ""
    s = text.lower() if to_lower else text
    s = _FUZZY_STRIP_PATTERN.sub("", s)
    return s.strip()


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def load_keywords_from_config() -> list[tuple[str, str]]:
    """从配置的 keywords 列表加载 (intent, keyword)"""
    settings = get_settings()
    pairs = []
    for item in settings.rules.keywords:
        intent = item.get("intent") or item.get("intent_name")
        kw = item.get("keyword") or item.get("keywords") or ""
        if isinstance(kw, list):
            for k in kw:
                if k:
                    pairs.append((str(intent).strip(), str(k).strip()))
        else:
            if intent and kw:
                pairs.append((str(intent).strip(), str(kw).strip()))
    return pairs


def load_keywords_from_excel() -> list[tuple[str, str]]:
    """从 Excel 加载 (intent, keyword)，列名由配置指定"""
    settings = get_settings()
    base = _project_root()
    path = base / settings.rules.excel_path
    if not path.exists():
        return []
    wb = openpyxl.load_workbook(path, read_only=True)
    sheet = wb[settings.rules.excel_sheet]
    intent_col = settings.rules.excel_intent_column
    keyword_col = settings.rules.excel_keyword_column
    headers = [c.value for c in next(sheet.iter_rows(min_row=1, max_row=1))]
    try:
        idx_intent = headers.index(intent_col)
    except ValueError:
        wb.close()
        return []
    # 支持列名 keyword 或 keywords（如 kw_intent_df.xlsx）
    try:
        idx_kw = headers.index(keyword_col)
    except ValueError:
        alt = "keywords" if keyword_col == "keyword" else "keyword"
        try:
            idx_kw = headers.index(alt)
        except ValueError:
            wb.close()
            return []
    pairs = []
    for row in sheet.iter_rows(min_row=2):
        intent = row[idx_intent].value
        kw = row[idx_kw].value
        if intent and kw:
            pairs.append((str(intent).strip(), str(kw).strip()))
    wb.close()
    return pairs


async def load_keywords_from_database() -> list[tuple[str, str]]:
    """从数据库表加载 (intent, keyword)"""
    try:
        import aiosqlite
    except ImportError:
        return []
    settings = get_settings()
    url = settings.rules.database_url
    if not url.startswith("sqlite"):
        # 可扩展为 asyncpg 等
        return []
    # sqlite:///data/intent.db -> data/intent.db
    db_path = url.replace("sqlite:///", "")
    base = _project_root()
    if not db_path.startswith("/") and ":" not in db_path:
        db_path = str(base / db_path)
    if not Path(db_path).exists():
        return []
    table = settings.rules.database_table
    intent_col = settings.rules.database_intent_column
    kw_col = settings.rules.database_keyword_column
    pairs = []
    async with aiosqlite.connect(db_path) as db:
        async with db.execute(
            f"SELECT \"{intent_col}\", \"{kw_col}\" FROM \"{table}\""
        ) as cur:
            async for row in cur:
                if row[0] and row[1]:
                    pairs.append((str(row[0]).strip(), str(row[1]).strip()))
    return pairs


def get_all_keyword_pairs() -> list[tuple[str, str]]:
    """根据配置的 keyword_source 从 config / excel / database 加载关键词"""
    settings = get_settings()
    source = (settings.rules.keyword_source or "config").lower()
    if source == "excel":
        return load_keywords_from_excel()
    if source == "database":
        import asyncio
        return asyncio.run(load_keywords_from_database())
    return load_keywords_from_config()


class RuleMatcher:
    """关键词规则匹配器"""

    def __init__(self):
        self._pairs: list[tuple[str, str]] = []
        self._reload()

    def _reload(self) -> None:
        self._pairs = get_all_keyword_pairs()

    def reload(self) -> None:
        self._reload()

    def count(self) -> int:
        return len(self._pairs)

    def match(self, text: str) -> Optional[tuple[str, float]]:
        """
        匹配一条用户输入，返回 (intent, confidence) 或 None。
        匹配默认大小写不敏感，且模糊匹配：忽略单引号、常见标点与多余空格。
        """
        if not text or not self._pairs:
            return None
        settings = get_settings()
        case_sensitive = settings.rules.case_sensitive
        mode = (settings.rules.match_mode or "contains").lower()
        to_lower = not case_sensitive
        raw = text.strip()
        # 模糊匹配：规范化文本（忽略单引号、标点、多余空格）
        check = _normalize_for_fuzzy(raw, to_lower=to_lower)
        if not check and raw:
            check = raw if case_sensitive else raw.lower()
        best_intent: Optional[str] = None
        best_score = 0.0

        for intent, keyword in self._pairs:
            k = _normalize_for_fuzzy(keyword, to_lower=to_lower) or (
                keyword if case_sensitive else keyword.lower()
            )
            if not k:
                continue
            if mode == "exact":
                if check == k:
                    return (intent, 1.0)
            elif mode == "regex":
                # 正则模式在原文上匹配，不做模糊规范化
                search_in = raw if case_sensitive else raw.lower()
                if re.search(keyword, raw, 0 if case_sensitive else re.I):
                    return (intent, 1.0)
            else:  # contains
                if k in check:
                    score = len(keyword) / max(len(check), 1)
                    if score > best_score:
                        best_score = min(1.0, score)
                        best_intent = intent

        if best_intent is not None:
            return (best_intent, best_score if best_score > 0 else 1.0)
        return None


_rule_matcher: Optional[RuleMatcher] = None


def get_rule_matcher() -> RuleMatcher:
    global _rule_matcher
    if _rule_matcher is None:
        _rule_matcher = RuleMatcher()
    return _rule_matcher
