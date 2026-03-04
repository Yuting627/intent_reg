"""
测试 Qwen 文本 Embedding：从 data/product_embedding.xlsx 读取 content 列，
调用配置的 Qwen embedding 接口，将结果存为 JSON。

JSON 格式：列表，每项为 {"商品ID": "", "content": "", "embedding": [...]}

用法（在项目根目录执行）：
  python scripts/run_product_embedding.py           # 全量
  python scripts/run_product_embedding.py --test-one  # 仅测一行并打印结果
"""
from pathlib import Path
import json
import sys
import time
import ssl

# 保证项目根在 path 中
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import openpyxl
from app.core.config import get_settings
from app.services.qwen_embedding import embed_text

# 配置
EXCEL_PATH = _project_root / "data" / "product_embedding.xlsx"
OUTPUT_JSON_PATH = _project_root / "data" / "product_embedding_result.json"
CHECKPOINT_PATH = _project_root / "data" / "product_embedding_checkpoint.json"
BATCH_SIZE = 10  # Qwen 单次最多 10 条
MAX_RETRIES = 3
RETRY_DELAY_SEC = 3


def embed_text_with_retry(texts, q):
    """对 SSL/连接错误重试后调用 embed_text。"""
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            return embed_text(
                texts, q.api_key, q.text_base_url or None,
                q.text_model, q.text_dimensions,
            )
        except (ssl.SSLError, OSError, ConnectionError) as e:
            last_err = e
            if attempt < MAX_RETRIES - 1:
                print(f"\n  网络/SSL 错误，{RETRY_DELAY_SEC} 秒后重试 ({attempt + 1}/{MAX_RETRIES})：{e}")
                time.sleep(RETRY_DELAY_SEC)
                continue
            raise last_err
        except Exception:
            raise
    if last_err is not None:
        raise last_err
    raise RuntimeError("embed_text retry exhausted")


def write_result(rows: list, all_embeddings: list, path: Path) -> None:
    """将 rows 与 all_embeddings 按行对应写出为 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    result = [
        {"商品ID": rid, "content": content, "embedding": emb}
        for (rid, content), emb in zip(rows, all_embeddings)
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def read_excel_content(excel_path: Path):
    """读取 Excel，返回 [(商品ID, content), ...]。"""
    if not excel_path.exists():
        raise FileNotFoundError(f"文件不存在: {excel_path}")
    wb = openpyxl.load_workbook(excel_path, read_only=True)
    ws = wb.active
    if ws is None:
        wb.close()
        raise ValueError("工作簿无活动工作表")
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        wb.close()
        return []
    header = [str(h).strip() if h is not None else "" for h in rows[0]]
    # 找 商品ID 和 content 列（不区分大小写）
    id_col = None
    content_col = None
    for i, h in enumerate(header):
        if h == "商品ID" or h.lower() == "商品id":
            id_col = i
        if h == "content" or h.lower() == "content":
            content_col = i
    if content_col is None:
        wb.close()
        raise ValueError(f"未找到列 'content'，当前表头: {header}")
    if id_col is None:
        id_col = 0  # 若无商品ID，用第一列或行号
    out = []
    for idx, row in enumerate(rows[1:], start=2):
        id_val = "" if id_col >= len(row) or row[id_col] is None else str(row[id_col]).strip()
        content_val = "" if content_col >= len(row) or row[content_col] is None else str(row[content_col]).strip()
        if not id_val and id_col == 0:
            id_val = str(idx)
        out.append((id_val, content_val))
    wb.close()
    return out


def run_test_one():
    """仅测试第一行数据，请求 embedding 并打印结果。"""
    print(f"读取 Excel（仅第一行）: {EXCEL_PATH}")
    rows = read_excel_content(EXCEL_PATH)
    if not rows:
        print("表内无数据（仅有表头或空表）。")
        return
    rid, content = rows[0]
    text = content if content else " "
    print(f"商品ID: {rid}")
    print(f"content: {text[:200]}{'...' if len(text) > 200 else ''}")
    settings = get_settings()
    q = settings.qwen_embedding
    if not q or not q.api_key:
        raise SystemExit("未配置 qwen_embedding.api_key，请在 config/config.yaml 中配置。")
    print("请求 Qwen 文本 Embedding...")
    embs = embed_text_with_retry([text], q)
    emb = embs[0]
    result = {"商品ID": rid, "content": content, "embedding": emb}
    print("\n--- 结果 ---")
    print(json.dumps({"商品ID": result["商品ID"], "content": result["content"]}, ensure_ascii=False, indent=2))
    print(f"embedding: 共 {len(emb)} 维")
    print(f"  前 8 维: {emb[:8]}")
    print(f"  后 8 维: {emb[-8:]}")
    print("\n完整结果（JSON，embedding 仅展示前5维）：")
    preview = {"商品ID": result["商品ID"], "content": result["content"], "embedding前5维": emb[:5], "embedding总维度": len(emb)}
    print(json.dumps(preview, ensure_ascii=False, indent=2))


def main():
    print(f"读取 Excel: {EXCEL_PATH}")
    rows = read_excel_content(EXCEL_PATH)
    if not rows:
        print("表内无数据（仅有表头或空表）。")
        return
    total = len(rows)
    settings = get_settings()
    q = settings.qwen_embedding
    if not q or not q.api_key:
        raise SystemExit("未配置 qwen_embedding.api_key，请在 config/config.yaml 中配置。")

    # 断点恢复：若有 checkpoint 则从断点继续
    start_index = 0
    all_embeddings: list = []
    if CHECKPOINT_PATH.exists() and OUTPUT_JSON_PATH.exists():
        try:
            with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
                cp = json.load(f)
            last = cp.get("last_completed_index", -1)
            with open(OUTPUT_JSON_PATH, "r", encoding="utf-8") as f:
                partial = json.load(f)
            if isinstance(partial, list) and len(partial) == last + 1:
                start_index = last + 1
                all_embeddings = [item["embedding"] for item in partial]
                print(f"从断点恢复：已完成 {len(all_embeddings)} 条，从第 {start_index + 1} 行继续")
            else:
                print("断点文件与结果行数不一致，将从头开始")
        except (json.JSONDecodeError, KeyError) as e:
            print(f"读取断点失败 ({e})，将从头开始")

    num_remaining = total - start_index
    if num_remaining <= 0:
        print("已全部完成，无需继续。")
        if CHECKPOINT_PATH.exists():
            try:
                CHECKPOINT_PATH.unlink()
            except OSError:
                pass
        return
    num_batches_remaining = (num_remaining + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"共 {total} 行，本次待处理 {num_remaining} 行（{num_batches_remaining} 批），每批最多 {BATCH_SIZE} 条")

    for start in range(start_index, total, BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        texts = [r[1] for r in batch]
        texts = [t if t else " " for t in texts]
        done_count = len(all_embeddings) + len(batch)
        pct = int(100 * done_count / total)
        bar_len = 20
        filled = min(int(bar_len * done_count / total), bar_len)
        bar = "=" * filled + " " * (bar_len - filled)
        batch_num = (start - start_index) // BATCH_SIZE + 1
        print(f"  [{bar}] {pct:3d}%  批次 {batch_num}/{num_batches_remaining}  正在请求...", end=" ", flush=True)
        try:
            embs = embed_text_with_retry(texts, q)
        except Exception as e:
            print("失败")
            print(f"请求失败原因: {e}")
            # 写出已完成的进度并记录断点
            write_result(rows, all_embeddings, OUTPUT_JSON_PATH)
            last_completed = start - 1
            CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                json.dump({"last_completed_index": last_completed}, f, ensure_ascii=False)
            print(f"已保存进度：完成 {len(all_embeddings)} 条 -> {OUTPUT_JSON_PATH}")
            print(f"断点已记录 -> {CHECKPOINT_PATH}，下次运行将从第 {start + 1} 行继续")
            sys.exit(1)
        all_embeddings.extend(embs)
        print(f"完成 ({done_count}/{total} 条)")
        # 每批成功后立即写入结果和断点，便于中断后恢复
        write_result(rows, all_embeddings, OUTPUT_JSON_PATH)
        with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
            json.dump({"last_completed_index": start + len(batch) - 1}, f, ensure_ascii=False)

    print("全部请求完成。")
    write_result(rows, all_embeddings, OUTPUT_JSON_PATH)
    if CHECKPOINT_PATH.exists():
        try:
            CHECKPOINT_PATH.unlink()
            print("已清除断点文件")
        except OSError as e:
            print(f"已全部完成，但删除断点文件失败（可手动删除）: {CHECKPOINT_PATH}\n  {e}")
    print(f"已写入: {OUTPUT_JSON_PATH}（共 {len(all_embeddings)} 条）")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--test-one", "-1"):
        run_test_one()
    else:
        main()
