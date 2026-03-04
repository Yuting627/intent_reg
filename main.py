"""意图识别 API - 主入口"""
import app.utf8_fix  # noqa: F401  # Windows UTF-8 默认编码，避免 gbk 解码错误
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.api import router as api_router
from app.core.config import get_settings

app = FastAPI(
    title="意图识别 API",
    description="规则匹配 + Embedding/ML + LLM 多策略意图识别",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api", tags=["intent"])

# 前端静态文件（main.py 在项目根目录，frontend 与 main.py 同级的 frontend 文件夹）
frontend_path = Path(__file__).resolve().parent / "frontend"
if frontend_path.exists():
    app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    port = settings.server_port
    print(f"\n  → 请在浏览器中打开:  http://127.0.0.1:{port}  或  http://localhost:{port}")
    print(f"  → 不要使用 0.0.0.0 作为访问地址（0.0.0.0 仅表示服务监听本机所有网卡）\n")
    uvicorn.run(
        "main:app",
        host=settings.server_host,
        port=port,
        reload=True,
    )
